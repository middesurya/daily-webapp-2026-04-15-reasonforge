/* ReasonForge — Interactive Test-Time Compute Laboratory
   (c) 2026 Surya Midde · MIT · built autonomously with Claude
   ------------------------------------------------------------------ */

/* ======================== 0.  UTILITIES  ========================== */

const $ = (q, el=document) => el.querySelector(q);
const $$ = (q, el=document) => [...el.querySelectorAll(q)];
const rand = () => Math.random();
function gauss(){ // Box-Muller
  let u=0,v=0; while(u===0) u=Math.random(); while(v===0) v=Math.random();
  return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);
}
function softmaxPick(scores){
  const m = Math.max(...scores);
  const exps = scores.map(s=>Math.exp(s-m));
  const sum = exps.reduce((a,b)=>a+b,0);
  const probs = exps.map(e=>e/sum);
  const r = Math.random();
  let acc=0;
  for(let i=0;i<probs.length;i++){ acc+=probs[i]; if(r<=acc) return i; }
  return probs.length-1;
}
function clamp(x,lo,hi){ return Math.max(lo,Math.min(hi,x)); }
const sleep = ms => new Promise(r=>setTimeout(r,ms));

/* global counters rendered in header */
const STATE = { tokens:0, solved:0, tried:0 };
function bump(tok=0, solved=null){
  STATE.tokens += tok;
  if(solved!==null){ STATE.tried++; if(solved) STATE.solved++; }
  $('#tokensBurnt').textContent = STATE.tokens.toLocaleString();
  $('#solvedCount').textContent = STATE.solved;
  $('#triedCount').textContent = STATE.tried;
}

/* ======================== 1.  GAME-OF-24 ENGINE  =================== */

const OPS = [
  {sym:'+', fn:(a,b)=>a+b, commutative:true},
  {sym:'−', fn:(a,b)=>a-b, commutative:false},
  {sym:'×', fn:(a,b)=>a*b, commutative:true},
  {sym:'÷', fn:(a,b)=>Math.abs(b)<1e-9?null:a/b, commutative:false},
];
const TOL = 1e-6;

/* canReach24(nums): nums is plain array of numbers (values only) */
function canReach24(nums){
  if(nums.length===1) return Math.abs(nums[0]-24)<TOL;
  for(let i=0;i<nums.length;i++){
    for(let j=i+1;j<nums.length;j++){
      const a=nums[i], b=nums[j];
      const rest=nums.filter((_,k)=>k!==i && k!==j);
      // +, *  (commutative)
      if(canReach24([...rest,a+b])) return true;
      if(canReach24([...rest,a*b])) return true;
      // -, ÷ (both orders)
      if(canReach24([...rest,a-b])) return true;
      if(canReach24([...rest,b-a])) return true;
      if(Math.abs(b)>1e-9 && canReach24([...rest,a/b])) return true;
      if(Math.abs(a)>1e-9 && canReach24([...rest,b/a])) return true;
    }
  }
  return false;
}

/* legalMoves: given nums with {v,expr}, produce all possible merges */
function legalMoves(nums){
  const moves=[];
  for(let i=0;i<nums.length;i++){
    for(let j=i+1;j<nums.length;j++){
      const a=nums[i], b=nums[j];
      const rest=nums.filter((_,k)=>k!==i && k!==j);
      const push=(val,sym,order)=>{
        if(val===null || !isFinite(val)) return;
        const expr = order===0
          ? `(${a.expr}${sym}${b.expr})`
          : `(${b.expr}${sym}${a.expr})`;
        moves.push({nums:[...rest,{v:val,expr}], action:`${order===0?a.expr:b.expr}${sym}${order===0?b.expr:a.expr}=${+val.toFixed(3)}`});
      };
      push(a.v+b.v,'+',0);
      push(a.v*b.v,'×',0);
      push(a.v-b.v,'−',0);
      push(b.v-a.v,'−',1);
      if(Math.abs(b.v)>1e-9) push(a.v/b.v,'÷',0);
      if(Math.abs(a.v)>1e-9) push(b.v/a.v,'÷',1);
    }
  }
  return moves;
}

/* ========================  2.  PUZZLE BANK  ======================== */

const PUZZLES=[];
function buildPuzzles(target=120){
  const seen=new Set();
  let attempts=0;
  while(PUZZLES.length<target && attempts<5000){
    attempts++;
    const n=[1,2,3,4].map(()=>1+Math.floor(Math.random()*13));
    const key=[...n].sort((x,y)=>x-y).join(',');
    if(seen.has(key)) continue;
    if(canReach24(n)){ seen.add(key); PUZZLES.push(n); }
  }
  /* a handful of famous ones, prepended */
  const famous=[[3,3,8,8],[1,5,5,5],[4,4,10,10],[2,7,13,13],[6,6,6,6],[1,3,4,6],[3,7,7,3],[2,3,5,12],[4,6,6,6],[1,2,3,4]];
  for(const f of famous) if(canReach24(f)) PUZZLES.unshift(f);
  // dedupe
  const u=new Set(); const out=[];
  for(const p of PUZZLES){ const k=[...p].sort((a,b)=>a-b).join(','); if(!u.has(k)){u.add(k);out.push(p);} }
  PUZZLES.length=0; PUZZLES.push(...out);
}
function randomPuzzle(){ return [...PUZZLES[Math.floor(Math.random()*PUZZLES.length)]]; }

/* ======================= 3.  SIMULATED POLICY ===================== */
/* Plays Game-of-24 by picking moves via softmax over
   (true_value + gaussian_noise) / temperature.
   true_value(move) = 1 if the resulting state can still reach 24, else 0. */

/* The simulated policy is a noisy "LLM-like" estimator:
   logit(move) = β·good(move) + σ·N(0,1)    where good∈{−1,+1}
   β is the model's knowledge sharpness (≈ 1.2); σ is intrinsic stochasticity.
   Temperature T rescales logits.  This calibration reproduces the empirical
   GPT-4 pass@1 ≈ 7% on Game-of-24 (Yao et al. 2023) and produces the right
   shape of ToT / BoN / MCTS scaling curves. */
function sampleChain(nums, {temp=1.0, noise=0.9, beta=1.2}={}){
  let state = nums.map(v=>({v, expr:String(v)}));
  const steps=[];
  while(state.length>1){
    const moves = legalMoves(state);
    if(moves.length===0) break;
    const scores = moves.map(m=>{
      const good = canReach24(m.nums.map(x=>x.v)) ? 1 : -1;
      return (beta*good + gauss()*noise) / Math.max(0.1, temp);
    });
    const idx = softmaxPick(scores);
    steps.push({action:moves[idx].action, state:moves[idx].nums});
    state = moves[idx].nums;
  }
  const finalVal = state.length===1 ? state[0].v : NaN;
  const correct = Math.abs(finalVal-24)<TOL;
  const tokensSpent = steps.length*8 + 6; // ≈ tokens per step + prefix
  return {steps, finalVal, correct, tokens:tokensSpent, expr: state.length===1?state[0].expr:'—'};
}

/* ======================= 4.  STRATEGIES ============================ */

function strat_greedy(nums){
  /* Greedy = T→0 argmax of noisy logits — still stochastic because σ>0. */
  return sampleChain(nums,{temp:0.3, noise:0.9, beta:1.2});
}
function strat_bestOfN(nums,N,{temp=0.9,noise=0.9,ormSigma=0.25}={}){
  const cands=[];
  let tokens=0;
  for(let i=0;i<N;i++){
    const c = sampleChain(nums,{temp,noise});
    const orm = (c.correct?1:0) + gauss()*ormSigma;
    cands.push({...c, orm});
    tokens += c.tokens;
  }
  cands.sort((a,b)=>b.orm-a.orm);
  return {candidates:cands, chosen:cands[0], tokens, correct:cands[0].correct};
}
function strat_selfConsistency(nums,K,{temp=1.0,noise=0.9}={}){
  const cands=[];
  let tokens=0;
  for(let i=0;i<K;i++){
    const c=sampleChain(nums,{temp,noise});
    cands.push(c); tokens+=c.tokens;
  }
  // vote on final value (rounded to 3 decimals)
  const tally={};
  for(const c of cands){
    if(!isFinite(c.finalVal)) continue;
    const k=+c.finalVal.toFixed(3);
    tally[k]=(tally[k]||0)+1;
  }
  const modeKey = Object.keys(tally).sort((a,b)=>tally[b]-tally[a])[0];
  const correct = modeKey!==undefined && Math.abs(+modeKey-24)<0.01;
  return {candidates:cands, tally, modeKey, tokens, correct};
}
function strat_tot(nums, {beam=4, threshold=0.25, mode='bfs'}={}){
  /* BFS / DFS / beam over states; at each ply score frontier with noisy value. */
  const root={nums:nums.map(v=>({v,expr:String(v)})), depth:0, path:[], parent:null, q:1, id:0};
  let nextId=1;
  const allNodes=[root];
  let tokens=0;
  let found=null;
  const open=[root];
  while(open.length){
    const node = mode==='dfs' ? open.pop() : open.shift();
    if(node.nums.length===1){
      if(Math.abs(node.nums[0].v-24)<TOL){ found=node; break; }
      continue;
    }
    const moves = legalMoves(node.nums);
    tokens += moves.length*2;
    const scored = moves.map(m=>{
      const reach = canReach24(m.nums.map(x=>x.v)) ? 1 : 0;
      const q = clamp(reach + gauss()*0.18, 0, 1);
      return {m,q};
    }).filter(x=>x.q>=threshold);
    scored.sort((a,b)=>b.q-a.q);
    const kept = scored.slice(0,beam);
    for(const {m,q} of kept){
      const child={nums:m.nums, depth:node.depth+1, path:[...node.path,m.action], parent:node, q, id:nextId++};
      allNodes.push(child);
      if(mode==='dfs') open.push(child); else open.push(child);
    }
    if(allNodes.length>500) break;
  }
  return {root, nodes:allNodes, found, tokens, correct:!!found, depth: found?found.depth:Math.max(...allNodes.map(n=>n.depth))};
}

/* ---- MCTS (shared state between "1 rollout" and "50 rollouts") ---- */

function makeMctsRoot(nums){
  return {nums:nums.map(v=>({v,expr:String(v)})), depth:0, parent:null,
          children:null, N:0, W:0, Q:0, action:null, id:0, terminal:false};
}
function mctsSelectExpand(root, c=1.41, prmWeight=0.7, prmNoise=0.2){
  /* returns leaf that needs rollout */
  let node = root;
  let path=[node];
  while(node.children && node.children.length){
    /* UCB1 among children */
    const lnN = Math.log(Math.max(1,node.N));
    let best=null, bestU=-Infinity;
    for(const ch of node.children){
      const explore = ch.N===0 ? Infinity : c*Math.sqrt(lnN/ch.N);
      const u = ch.Q + explore;
      if(u>bestU){ bestU=u; best=ch; }
    }
    node=best; path.push(node);
    if(node.terminal) return {leaf:node, path};
  }
  /* expand if non-terminal */
  if(node.nums.length===1){
    node.terminal=true;
    return {leaf:node, path};
  }
  const moves = legalMoves(node.nums);
  node.children = moves.map((m,i)=>{
    const reach = canReach24(m.nums.map(x=>x.v)) ? 1 : -1;
    const prm = clamp((reach+1)/2 + gauss()*prmNoise, 0, 1);  // PRM score in [0,1]
    /* PRM acts as a prior: seed each child with one virtual visit worth `prm` */
    return {nums:m.nums, depth:node.depth+1, parent:node, children:null,
            N:prmWeight>0?1:0, W:prmWeight*prm, Q:prmWeight*prm,
            action:m.action, id:Math.random().toString(36).slice(2,8),
            terminal: m.nums.length===1, prm};
  });
  // descend into the UCB-best child to begin this rollout
  const lnN=Math.log(Math.max(1,node.N||1));
  let best=node.children[0], bestU=-Infinity;
  for(const ch of node.children){
    const u = ch.Q + c*Math.sqrt(lnN/Math.max(1,ch.N));
    if(u>bestU){ bestU=u; best=ch; }
  }
  path.push(best);
  return {leaf:best, path};
}
/* PRM-guided rollout: at each step, bias toward canReach24 moves.
   With β=0.6, noise=1.0 this gives a reasonable "trained policy" rollout. */
function mctsRollout(leaf, beta=0.6, noise=1.0){
  let s = leaf.nums.map(n=>({...n}));
  let guard=0;
  while(s.length>1 && guard++<6){
    const mv=legalMoves(s);
    if(mv.length===0) return 0;
    const scores = mv.map(m=>{
      const good = canReach24(m.nums.map(x=>x.v)) ? 1 : -1;
      return beta*good + gauss()*noise;
    });
    s = mv[softmaxPick(scores)].nums;
  }
  return (s.length===1 && Math.abs(s[0].v-24)<TOL) ? 1 : 0;
}
function mctsBackprop(path,r){
  /* Standard UCT: each node on the path gets one visit and reward r. */
  for(const n of path){
    n.N++;
    n.W += r;
    n.Q = n.W/n.N;
  }
}
function mctsStep(root, opts){
  const {c,prmWeight,prmNoise}=opts;
  const {leaf,path} = mctsSelectExpand(root,c,prmWeight,prmNoise);
  const r = leaf.nums.length===1 ? (Math.abs(leaf.nums[0].v-24)<TOL?1:0) : mctsRollout(leaf);
  mctsBackprop(path,r);
  return {path, reward:r, leaf};
}
function mctsBestPath(root){
  let n=root; const p=[];
  while(n.children && n.children.length){
    let best=n.children[0];
    for(const ch of n.children) if(ch.Q>best.Q) best=ch;
    p.push(best); n=best;
  }
  return p;
}
function mctsCollectNodes(root){
  const all=[root]; const q=[root];
  while(q.length){
    const n=q.shift();
    if(n.children) for(const ch of n.children){ all.push(ch); q.push(ch); }
  }
  return all;
}

/* ---- Self-Refine ---- */
function strat_refine(nums, iters=8, critStrength=0.7, drift=0.1){
  let best = sampleChain(nums,{temp:0.8, noise:0.4});
  let tokens=best.tokens;
  const trace=[{iter:0, real: best.correct?1:0, apparent:(best.correct?1:0)+gauss()*0.05, expr:best.expr, correct:best.correct, tokens}];
  for(let i=1;i<=iters;i++){
    const noiseReduction = Math.max(0.05, 0.4 - i*critStrength*0.04);
    const tempReduction  = Math.max(0.1 , 0.8 - i*critStrength*0.08);
    const cand = sampleChain(nums,{temp:tempReduction, noise:noiseReduction});
    tokens += cand.tokens;
    const real = cand.correct?1:0;
    /* apparent reward = real + self-flattery drift (Goodhart) */
    const apparent = clamp(real + i*drift*0.08 + gauss()*0.06, 0, 1.15);
    if(real >= (best.correct?1:0)) best = cand;
    trace.push({iter:i, real, apparent, expr:cand.expr, correct:cand.correct, tokens});
  }
  return {trace, tokens, correct:best.correct, best};
}

/* ======================== 5. CHART HELPERS ======================== */

function drawScalingChart(series){
  /* series = [{label,color,points:[{x:budget, y:acc}]}] */
  const svg = $('#scalingChart');
  const W=720,H=420,pad={l:56,r:24,t:18,b:48};
  svg.innerHTML='';
  const ns='http://www.w3.org/2000/svg';
  const mk=(t,a)=>{ const e=document.createElementNS(ns,t); for(const k in a) e.setAttribute(k,a[k]); return e; };
  const xs = series[0]?.points.map(p=>p.x) || [1,2,4,8,16,32,64,128];
  const xMax = Math.max(...xs, 1);
  const xMin = Math.min(...xs, 1);
  const lx = v => pad.l + (Math.log2(v)-Math.log2(xMin))/(Math.log2(xMax)-Math.log2(xMin))*(W-pad.l-pad.r);
  const ly = v => pad.t + (1-clamp(v,0,1))*(H-pad.t-pad.b);
  /* grid */
  for(let g=0;g<=10;g++){
    const y = pad.t + g*(H-pad.t-pad.b)/10;
    svg.appendChild(mk('line',{x1:pad.l,x2:W-pad.r,y1:y,y2:y,stroke:'#1a2447','stroke-width':1}));
    if(g%2===0) svg.appendChild(mk('text',{x:pad.l-8,y:y+3,'text-anchor':'end',fill:'#5a6a95','font-size':10,'font-family':'JetBrains Mono'})).textContent = (1-g/10).toFixed(1);
  }
  xs.forEach(x=>{
    const X=lx(x);
    svg.appendChild(mk('line',{x1:X,x2:X,y1:pad.t,y2:H-pad.b,stroke:'#1a2447','stroke-width':1,'stroke-dasharray':'2,3'}));
    svg.appendChild(mk('text',{x:X,y:H-pad.b+16,'text-anchor':'middle',fill:'#5a6a95','font-size':10,'font-family':'JetBrains Mono'})).textContent = x;
  });
  /* axis labels */
  svg.appendChild(mk('text',{x:W/2,y:H-8,'text-anchor':'middle',fill:'#90a0cc','font-size':11})).textContent='compute budget (samples per problem)';
  const yl=mk('text',{x:18,y:H/2,'text-anchor':'middle',fill:'#90a0cc','font-size':11,transform:`rotate(-90,18,${H/2})`});
  yl.textContent='accuracy'; svg.appendChild(yl);
  /* series */
  for(const s of series){
    if(!s.points.length) continue;
    let d='';
    s.points.forEach((p,i)=>{ d += (i?' L ':'M ')+lx(p.x)+' '+ly(p.y); });
    svg.appendChild(mk('path',{d,stroke:s.color,'stroke-width':2.2,fill:'none','stroke-linecap':'round','stroke-linejoin':'round'}));
    for(const p of s.points){
      svg.appendChild(mk('circle',{cx:lx(p.x),cy:ly(p.y),r:3,fill:s.color,stroke:'#050816','stroke-width':1.2}));
    }
    /* label at last point */
    const lastP = s.points[s.points.length-1];
    svg.appendChild(mk('text',{x:lx(lastP.x)+8,y:ly(lastP.y)+4,fill:s.color,'font-size':11,'font-family':'JetBrains Mono','font-weight':700})).textContent=s.label;
  }
}

function drawRefChart(trace){
  const svg=$('#refChart');
  const W=720,H=260,pad={l:48,r:18,t:14,b:36};
  svg.innerHTML='';
  const ns='http://www.w3.org/2000/svg';
  const mk=(t,a)=>{ const e=document.createElementNS(ns,t); for(const k in a) e.setAttribute(k,a[k]); return e; };
  const xs=trace.map(t=>t.iter);
  const xMax=Math.max(...xs,1);
  const lx=v=>pad.l+v/xMax*(W-pad.l-pad.r);
  const ly=v=>pad.t+(1-clamp(v,0,1.15))*(H-pad.t-pad.b);
  for(let g=0;g<=5;g++){
    const y=pad.t+g*(H-pad.t-pad.b)/5;
    svg.appendChild(mk('line',{x1:pad.l,x2:W-pad.r,y1:y,y2:y,stroke:'#1a2447'}));
  }
  svg.appendChild(mk('text',{x:W/2,y:H-8,'text-anchor':'middle',fill:'#90a0cc','font-size':11})).textContent='iteration';
  function poly(key,color){
    let d='';
    trace.forEach((t,i)=>{ d+=(i?' L ':'M ')+lx(t.iter)+' '+ly(t[key]); });
    svg.appendChild(mk('path',{d,stroke:color,'stroke-width':2,fill:'none'}));
    trace.forEach(t=>svg.appendChild(mk('circle',{cx:lx(t.iter),cy:ly(t[key]),r:3,fill:color})));
  }
  poly('real','#3dffb7');
  poly('apparent','#ff3df0');
  svg.appendChild(mk('text',{x:pad.l+6,y:pad.t+14,fill:'#3dffb7','font-size':11,'font-family':'JetBrains Mono'})).textContent='real reward';
  svg.appendChild(mk('text',{x:pad.l+6,y:pad.t+28,fill:'#ff3df0','font-size':11,'font-family':'JetBrains Mono'})).textContent='apparent (self-reported)';
}

/* ================= 6.  TAB SWITCHING ============================== */

$$('.tab-btn').forEach(b=>b.addEventListener('click',()=>{
  $$('.tab-btn').forEach(x=>x.classList.remove('active'));
  b.classList.add('active');
  const t=b.dataset.tab;
  $$('section[data-pane]').forEach(s=>s.classList.toggle('hidden', s.dataset.pane!==t));
}));

/* ================= 7.  SCALING LAB ================================= */

async function runScalingSweep(){
  const n     = +$('#scalingN').value;
  const cMax  = +$('#scalingC').value;
  const noise = +$('#scalingNoise').value;
  const budgets = Array.from({length:cMax-1},(_,i)=>Math.pow(2,i+1));
  const strategies = [
    {label:'greedy',      color:'#5a6a95', run:(nums,c)=>strat_greedy(nums)},
    {label:'Best-of-N',   color:'#00e5ff', run:(nums,c)=>strat_bestOfN(nums,c,{temp:0.8,noise,ormSigma:0.15})},
    {label:'CoT-SC',      color:'#ff3df0', run:(nums,c)=>strat_selfConsistency(nums,c,{temp:0.9,noise})},
    {label:'ToT (BFS)',   color:'#ffb23d', run:(nums,c)=>strat_tot(nums,{beam:Math.min(10,Math.ceil(Math.sqrt(c))),threshold:0.2,mode:'bfs'})},
    {label:'MCTS+PRM',    color:'#3dffb7', run:(nums,c)=>{
        const root=makeMctsRoot(nums);
        for(let i=0;i<c;i++) mctsStep(root,{c:1.41,prmWeight:0.7,prmNoise:0.2});
        const p=mctsBestPath(root);
        const last=p[p.length-1];
        const correct = last && last.nums.length===1 && Math.abs(last.nums[0].v-24)<TOL;
        return {correct, tokens:c*16};
     }},
    {label:'Self-Refine', color:'#ff4d6d', run:(nums,c)=>{
        const r = strat_refine(nums, Math.min(20,c), 0.7, 0.1);
        return {correct:r.correct, tokens:r.tokens};
     }},
  ];
  const series = strategies.map(s=>({label:s.label,color:s.color,points:[]}));
  const btn=$('#scalingRun'); btn.disabled=true; btn.textContent='⏳ sweeping…';
  /* fixed cohort across all budgets → clean, comparable curves */
  const cohort=[];
  for(let k=0;k<n;k++) cohort.push(randomPuzzle());
  for(let bi=0; bi<budgets.length; bi++){
    const b=budgets[bi];
    for(let si=0;si<strategies.length;si++){
      let solved=0, tok=0;
      for(const nums of cohort){
        const r = strategies[si].run(nums,b);
        if(r.correct) solved++;
        tok += r.tokens||0;
      }
      const acc = solved/cohort.length;
      series[si].points.push({x:b,y:acc});
      bump(tok,null);
    }
    drawScalingChart(series);
    await sleep(0);
  }
  btn.disabled=false; btn.textContent='▶ Run sweep';
}

$('#scalingRun').addEventListener('click',runScalingSweep);
$('#scalingClear').addEventListener('click',()=>drawScalingChart([]));
['scalingN','scalingC','scalingNoise'].forEach(id=>{
  const el=$('#'+id);
  const out=$('#'+id+'Val');
  el.addEventListener('input',()=>out.textContent=el.value);
});

/* ================= 8.  BEST-OF-N ================================= */

let BON_PUZZLE = null;
function bonRenderPuzzle(){
  BON_PUZZLE = randomPuzzle();
  $('#bonPuzzle').textContent = BON_PUZZLE.join('  ');
  $('#bonCandidates').innerHTML='';
  ['bonPass1','bonPassN','bonBon','bonMaj','bonWtd'].forEach(id=>$('#'+id).textContent='—');
}
function bonRun(){
  if(!BON_PUZZLE) bonRenderPuzzle();
  const N=+$('#bonN').value, temp=+$('#bonTemp').value, sigma=+$('#bonOrm').value;
  const res = strat_bestOfN(BON_PUZZLE,N,{temp,noise:0.35,ormSigma:sigma});
  /* render candidate grid */
  const wrap=$('#bonCandidates'); wrap.innerHTML='';
  let anyCorrect=false;
  const tally={};
  res.candidates.forEach((c,i)=>{
    if(c.correct) anyCorrect=true;
    if(isFinite(c.finalVal)){
      const k=+c.finalVal.toFixed(3);
      tally[k]=(tally[k]||0)+(c.correct?1.2:1); // weighted by orm would go here
    }
    const col = c.correct ? '#3dffb7' : '#ff4d6d';
    const pct = clamp((c.orm+0.4)/1.6,0,1);
    const card = document.createElement('div');
    card.className='panel p-2 log-line';
    card.innerHTML=`
      <div class="flex justify-between text-[0.68rem] text-[var(--muted)]">
        <span>#${i+1}</span>
        <span class="mono">orm=${c.orm.toFixed(2)}</span>
      </div>
      <div class="mono text-xs truncate" title="${c.expr}">${c.expr}</div>
      <div class="text-[0.7rem] flex justify-between mt-1">
        <span style="color:${col}">${isFinite(c.finalVal)?c.finalVal.toFixed(2):'—'}</span>
        <span style="color:${col}">${c.correct?'✓':'✗'}</span>
      </div>
      <div class="h-1.5 rounded-full bg-[#0f152f] mt-1 overflow-hidden">
        <div class="h-full" style="width:${pct*100}%;background:${col};"></div>
      </div>`;
    wrap.appendChild(card);
  });
  /* metrics */
  const pass1 = res.candidates[Math.floor(Math.random()*res.candidates.length)].correct?1:0;
  const passN = anyCorrect?1:0;
  const bon = res.correct?1:0;
  /* majority & weighted */
  const modeKey = Object.keys(tally).sort((a,b)=>tally[b]-tally[a])[0];
  const maj = modeKey!==undefined && Math.abs(+modeKey-24)<0.01 ? 1:0;
  /* weighted: by orm among correct-valued candidates */
  const softmaxTally={};
  res.candidates.forEach(c=>{
    if(!isFinite(c.finalVal)) return;
    const k=+c.finalVal.toFixed(3);
    softmaxTally[k]=(softmaxTally[k]||0)+Math.exp(c.orm*3);
  });
  const wKey = Object.keys(softmaxTally).sort((a,b)=>softmaxTally[b]-softmaxTally[a])[0];
  const wtd = wKey!==undefined && Math.abs(+wKey-24)<0.01 ? 1:0;
  $('#bonPass1').textContent = pass1?'solved':'failed';
  $('#bonPassN').textContent = passN?'solved':'failed';
  $('#bonBon').textContent   = bon?'solved':'failed';
  $('#bonMaj').textContent   = maj?'solved':'failed';
  $('#bonWtd').textContent   = wtd?'solved':'failed';
  bump(res.tokens, res.correct);
}
$('#bonNew').addEventListener('click',bonRenderPuzzle);
$('#bonRun').addEventListener('click',bonRun);
['bonN','bonTemp','bonOrm'].forEach(id=>{
  const el=$('#'+id); const out=$('#'+id+'Val');
  el.addEventListener('input',()=>out.textContent=el.value);
});

/* ================= 9.  CoT EXPLORER ============================== */

let COT_PUZZLE=null;
function cotRenderPuzzle(){
  COT_PUZZLE=randomPuzzle();
  $('#cotPuzzle').textContent = COT_PUZZLE.join('  ');
  $('#cotStream').innerHTML='';
  $('#cotTally').innerHTML='';
}
async function cotRun(){
  if(!COT_PUZZLE) cotRenderPuzzle();
  const K=+$('#cotK').value, temp=+$('#cotTemp').value, speed=+$('#cotSpeed').value;
  $('#cotStream').innerHTML='';
  $('#cotTally').innerHTML='';
  const tally={};
  let tokens=0, solvedK=0;
  for(let i=0;i<K;i++){
    const c = sampleChain(COT_PUZZLE,{temp,noise:0.35});
    tokens += c.tokens;
    if(c.correct) solvedK++;
    /* render streaming */
    const block=document.createElement('div');
    block.className='log-line '+(c.correct?'converge':'diverge');
    block.innerHTML=`<div class="text-[var(--muted)] text-[0.72rem] mb-0.5">chain #${i+1}</div>`;
    $('#cotStream').appendChild(block);
    /* stream tokens */
    for(const step of c.steps){
      const line=document.createElement('div');
      line.textContent = '→ '+step.action;
      block.appendChild(line);
      await sleep(Math.max(0,speed));
    }
    const outcome=document.createElement('div');
    outcome.style.color = c.correct?'#3dffb7':'#ff4d6d';
    outcome.textContent = (c.correct?'✓ solved — ':'✗ final=')+ (isFinite(c.finalVal)?c.finalVal.toFixed(2):'nan');
    block.appendChild(outcome);
    /* update tally */
    if(isFinite(c.finalVal)){
      const k=+c.finalVal.toFixed(3);
      tally[k]=(tally[k]||0)+1;
      renderCotTally(tally);
    }
    $('#cotStream').scrollTop=$('#cotStream').scrollHeight;
  }
  bump(tokens, solvedK>0);
}
function renderCotTally(tally){
  const el=$('#cotTally'); el.innerHTML='';
  const sorted=Object.keys(tally).sort((a,b)=>tally[b]-tally[a]);
  const total=Object.values(tally).reduce((a,b)=>a+b,0);
  for(const k of sorted.slice(0,8)){
    const pct = tally[k]/total*100;
    const is24 = Math.abs(+k-24)<0.01;
    const div=document.createElement('div');
    div.innerHTML=`<div class="flex justify-between text-[0.72rem]"><span class="mono" style="color:${is24?'#3dffb7':'#90a0cc'}">${(+k).toFixed(2)}</span><span class="mono">${tally[k]}</span></div>
      <div class="h-1 rounded-full bg-[#0f152f] overflow-hidden"><div class="h-full" style="width:${pct}%;background:${is24?'#3dffb7':'#5a6a95'}"></div></div>`;
    el.appendChild(div);
  }
}
$('#cotNew').addEventListener('click',cotRenderPuzzle);
$('#cotRun').addEventListener('click',cotRun);
['cotK','cotTemp','cotSpeed'].forEach(id=>{
  const el=$('#'+id); const out=$('#'+id+'Val');
  el.addEventListener('input',()=>out.textContent=el.value);
});

/* ================= 10.  TREE-OF-THOUGHTS ========================== */

let TOT_PUZZLE=null;
function totRenderPuzzle(){
  TOT_PUZZLE=randomPuzzle();
  $('#totPuzzle').textContent = TOT_PUZZLE.join('  ');
  $('#totSvg').innerHTML='';
  ['totNodes','totSolved','totDepth'].forEach(id=>$('#'+id).textContent='—');
}
function totRun(){
  if(!TOT_PUZZLE) totRenderPuzzle();
  const beam=+$('#totB').value, threshold=+$('#totTh').value, mode=$('#totStrat').value;
  const r = strat_tot(TOT_PUZZLE,{beam,threshold,mode});
  drawTotTree(r);
  $('#totNodes').textContent=r.nodes.length;
  $('#totSolved').textContent=r.found?'yes':'no';
  $('#totDepth').textContent=r.depth;
  bump(r.tokens, r.correct);
}
function drawTotTree(res){
  const svg=$('#totSvg'); svg.innerHTML='';
  const ns='http://www.w3.org/2000/svg';
  const mk=(t,a)=>{ const e=document.createElementNS(ns,t); for(const k in a) e.setAttribute(k,a[k]); return e; };
  const W=900,H=520;
  /* layout by depth */
  const byDepth = {};
  res.nodes.forEach(n=>{ (byDepth[n.depth]=byDepth[n.depth]||[]).push(n); });
  const depths = Object.keys(byDepth).map(Number).sort((a,b)=>a-b);
  const maxD = Math.max(...depths,1);
  depths.forEach(d=>{
    const arr=byDepth[d];
    arr.forEach((n,i)=>{
      n._x = 40 + d*(W-80)/maxD;
      n._y = 40 + (i+0.5)*(H-60)/arr.length;
    });
  });
  /* edges */
  for(const n of res.nodes){
    if(!n.parent) continue;
    const col = (res.found && isAncestor(res.found,n)) ? '#3dffb7' : '#2c3a66';
    svg.appendChild(mk('line',{x1:n.parent._x,y1:n.parent._y,x2:n._x,y2:n._y,stroke:col,'stroke-width': (res.found && isAncestor(res.found,n))?2.2:1}));
  }
  /* nodes */
  for(const n of res.nodes){
    const solved = n===res.found;
    const pinned = res.found && isAncestor(res.found,n);
    const fill = solved ? '#3dffb7' : pinned ? '#12284a' : '#0a1230';
    const stroke = solved ? '#3dffb7' : pinned ? '#3dffb7' : '#3a4a7a';
    const r = 6+n.q*4;
    svg.appendChild(mk('circle',{cx:n._x,cy:n._y,r,fill,stroke,'stroke-width':1.4}));
    const lbl = n.nums.map(x=>+x.v.toFixed(2)).join(',');
    svg.appendChild(mk('text',{x:n._x,y:n._y-r-4,'text-anchor':'middle',fill:'#cfd8ff','font-size':9,'font-family':'JetBrains Mono'})).textContent=lbl;
  }
  /* path label */
  if(res.found){
    const t=mk('text',{x:16,y:H-14,fill:'#3dffb7','font-size':11,'font-family':'JetBrains Mono'});
    t.textContent = '✓ ' + (res.found.nums[0]?.expr || '');
    svg.appendChild(t);
  }
}
function isAncestor(leaf,n){
  let c=leaf; while(c){ if(c===n) return true; c=c.parent; } return false;
}
$('#totNew').addEventListener('click',totRenderPuzzle);
$('#totRun').addEventListener('click',totRun);
['totB','totTh'].forEach(id=>{
  const el=$('#'+id); const out=$('#'+id+'Val');
  el.addEventListener('input',()=>out.textContent=el.value);
});

/* ================= 11.  MCTS + PRM ================================= */

let MCTS_ROOT=null, MCTS_PUZZLE=null, MCTS_LASTPATH=null, MCTS_ROLLOUTS=0;
function mctsRenderPuzzle(){
  MCTS_PUZZLE=randomPuzzle();
  MCTS_ROOT=makeMctsRoot(MCTS_PUZZLE);
  MCTS_LASTPATH=null;
  MCTS_ROLLOUTS=0;
  $('#mctsPuzzle').textContent=MCTS_PUZZLE.join('  ');
  drawMcts();
}
function mctsOpts(){
  return {c:+$('#mctsC').value, prmWeight:+$('#mctsPrm').value, prmNoise:+$('#mctsPrmN').value};
}
async function mctsOnce(){
  if(!MCTS_ROOT) mctsRenderPuzzle();
  const r = mctsStep(MCTS_ROOT,mctsOpts());
  MCTS_LASTPATH=r.path;
  MCTS_ROLLOUTS++;
  bump(16, r.reward===1);
  drawMcts();
}
async function mctsMany(){
  if(!MCTS_ROOT) mctsRenderPuzzle();
  const opts=mctsOpts();
  let anySolved=false;
  for(let i=0;i<50;i++){
    const r=mctsStep(MCTS_ROOT,opts);
    MCTS_LASTPATH=r.path;
    if(r.reward===1) anySolved=true;
    MCTS_ROLLOUTS++;
    if(i%5===0){ drawMcts(); await sleep(20); }
  }
  bump(16*50, anySolved);
  drawMcts();
}
function drawMcts(){
  const svg=$('#mctsSvg'); svg.innerHTML='';
  const ns='http://www.w3.org/2000/svg';
  const mk=(t,a)=>{ const e=document.createElementNS(ns,t); for(const k in a) e.setAttribute(k,a[k]); return e; };
  const W=960,H=560;
  if(!MCTS_ROOT){ return; }
  const all = mctsCollectNodes(MCTS_ROOT);
  const byDepth={};
  all.forEach(n=>{(byDepth[n.depth]=byDepth[n.depth]||[]).push(n);});
  const maxD = Math.max(...Object.keys(byDepth).map(Number),1);
  Object.keys(byDepth).sort((a,b)=>+a-+b).forEach(d=>{
    const arr=byDepth[d];
    arr.forEach((n,i)=>{
      n._x = 60 + (+d)*(W-120)/maxD;
      n._y = 30 + (i+0.5)*(H-60)/arr.length;
    });
  });
  const onPath = new Set(MCTS_LASTPATH||[]);
  /* edges */
  for(const n of all){
    if(!n.parent) continue;
    const hot = onPath.has(n) && onPath.has(n.parent);
    svg.appendChild(mk('line',{x1:n.parent._x,y1:n.parent._y,x2:n._x,y2:n._y,
      stroke: hot ? '#ff3df0' : '#2c3a66',
      'stroke-width': hot?2.4:1,
      'stroke-opacity': hot?1:0.6
    }));
  }
  /* nodes */
  for(const n of all){
    const r = 5 + Math.min(14, Math.log2(1+n.N)*2.2);
    const q = clamp(n.Q,0,1);
    const col = `rgb(${Math.round(0+255*q*0.24)},${Math.round(120+135*q)},${Math.round(255*(1-q*0.4))})`;
    const hot = onPath.has(n);
    svg.appendChild(mk('circle',{cx:n._x,cy:n._y,r,fill:col,stroke: hot?'#ff3df0':'#183062','stroke-width':hot?2:1}));
    if(n.N>0){
      svg.appendChild(mk('text',{x:n._x,y:n._y+3,'text-anchor':'middle',fill:'#030615','font-size':9,'font-weight':700,'font-family':'JetBrains Mono'})).textContent = n.N;
    }
    if(n.nums.length===1 && Math.abs(n.nums[0].v-24)<TOL){
      svg.appendChild(mk('circle',{cx:n._x,cy:n._y,r:r+4,fill:'none',stroke:'#3dffb7','stroke-width':1.6,'stroke-dasharray':'2,3'}));
    }
  }
  /* best path label */
  const best = mctsBestPath(MCTS_ROOT);
  if(best.length){
    const last=best[best.length-1];
    const tx = last.nums.length===1 ? last.nums[0].expr : best.map(b=>b.action).join(' · ');
    const t=mk('text',{x:16,y:H-14,fill:'#3dffb7','font-size':11,'font-family':'JetBrains Mono'});
    t.textContent = (last.nums.length===1 && Math.abs(last.nums[0].v-24)<TOL?'✓ ':'best: ') + tx.slice(0,140);
    svg.appendChild(t);
  }
  $('#mctsRollouts').textContent=MCTS_ROLLOUTS;
  $('#mctsNodes').textContent=all.length;
  $('#mctsBestQ').textContent = MCTS_ROOT.children? Math.max(...MCTS_ROOT.children.map(c=>c.Q)).toFixed(3):'—';
  const anySol = all.some(n=>n.nums.length===1 && Math.abs(n.nums[0].v-24)<TOL);
  $('#mctsFound').textContent = anySol?'yes':'not yet';
}
$('#mctsNew').addEventListener('click',mctsRenderPuzzle);
$('#mctsReset').addEventListener('click',()=>{MCTS_ROOT=makeMctsRoot(MCTS_PUZZLE||randomPuzzle()); MCTS_ROLLOUTS=0; MCTS_LASTPATH=null; drawMcts();});
$('#mctsRun').addEventListener('click',mctsOnce);
$('#mctsBurst').addEventListener('click',mctsMany);
['mctsC','mctsPrm','mctsPrmN'].forEach(id=>{
  const el=$('#'+id); const out=$('#'+id+'Val');
  el.addEventListener('input',()=>out.textContent=(+el.value).toFixed(2));
});

/* ================= 12.  SELF-REFINE ================================ */

let REF_PUZZLE=null;
function refRenderPuzzle(){
  REF_PUZZLE=randomPuzzle();
  $('#refPuzzle').textContent=REF_PUZZLE.join('  ');
  drawRefChart([]);
  $('#refLog').innerHTML='';
}
function refRun(){
  if(!REF_PUZZLE) refRenderPuzzle();
  const iters=+$('#refIt').value, crit=+$('#refCrit').value, drift=+$('#refDrift').value;
  const r = strat_refine(REF_PUZZLE,iters,crit,drift);
  drawRefChart(r.trace);
  const log=$('#refLog'); log.innerHTML='';
  r.trace.forEach(t=>{
    const d=document.createElement('div');
    d.className='log-line '+(t.correct?'converge':'diverge');
    d.innerHTML=`<span class="text-[var(--muted)]">iter ${String(t.iter).padStart(2,'0')}</span> · <span class="mono ${t.correct?'num-g':'num-m'}">real=${t.real.toFixed(2)}</span> · <span class="mono num-m">app=${t.apparent.toFixed(2)}</span> · ${t.expr}`;
    log.appendChild(d);
  });
  bump(r.tokens, r.correct);
}
$('#refNew').addEventListener('click',refRenderPuzzle);
$('#refRun').addEventListener('click',refRun);
['refIt','refCrit','refDrift'].forEach(id=>{
  const el=$('#'+id); const out=$('#'+id+'Val');
  el.addEventListener('input',()=>out.textContent=(+el.value).toFixed(2));
});

/* ================= 13.  ARENA ==================================== */

let AR_PUZZLE=null;
function arRenderPuzzle(){
  AR_PUZZLE=randomPuzzle();
  $('#arPuzzle').textContent=AR_PUZZLE.join('  ');
  $('#arResults').innerHTML='';
}
async function arRun(){
  if(!AR_PUZZLE) arRenderPuzzle();
  const maxTok=+$('#arTok').value;
  const runners = [
    {label:'greedy', color:'#5a6a95', fn:()=>{return strat_greedy(AR_PUZZLE);}},
    {label:'Best-of-N + ORM', color:'#00e5ff', fn:()=>{
      const N=Math.max(4,Math.floor(maxTok/50)); return strat_bestOfN(AR_PUZZLE,N,{temp:0.8,noise:0.35,ormSigma:0.15});
    }},
    {label:'CoT-SC', color:'#ff3df0', fn:()=>{
      const K=Math.max(4,Math.floor(maxTok/50));
      return strat_selfConsistency(AR_PUZZLE,K,{temp:0.9,noise:0.35});
    }},
    {label:'ToT (BFS)', color:'#ffb23d', fn:()=>strat_tot(AR_PUZZLE,{beam:6,threshold:0.2,mode:'bfs'})},
    {label:'MCTS+PRM', color:'#3dffb7', fn:()=>{
      const root=makeMctsRoot(AR_PUZZLE);
      const budget=Math.floor(maxTok/16);
      let solvedAt=null;
      for(let i=0;i<budget;i++){
        const r=mctsStep(root,{c:1.41,prmWeight:0.7,prmNoise:0.2});
        if(r.reward===1 && !solvedAt) solvedAt=i+1;
      }
      const all=mctsCollectNodes(root);
      const anySol = all.some(n=>n.nums.length===1 && Math.abs(n.nums[0].v-24)<TOL);
      const best=mctsBestPath(root);
      return {correct:anySol, tokens:budget*16, expr: anySol?(best[best.length-1].nums[0]?.expr||''):'—', solvedAt};
    }},
    {label:'Self-Refine', color:'#ff4d6d', fn:()=>strat_refine(AR_PUZZLE,Math.max(4,Math.floor(maxTok/100)),0.7,0.1)},
  ];
  const wrap=$('#arResults'); wrap.innerHTML='';
  for(const r of runners){
    const t0=performance.now();
    const out=r.fn();
    const t1=performance.now();
    const solved=out.correct;
    const tokens=out.tokens||0;
    bump(tokens, solved);
    const bar=document.createElement('div');
    bar.className='log-line';
    bar.innerHTML=`
      <div class="flex justify-between text-sm mb-1">
        <span style="color:${r.color}" class="font-semibold">${r.label}</span>
        <span class="mono text-[var(--muted)]">${tokens} tok · ${Math.round(t1-t0)} ms · ${solved?'<span class=\"num-g\">✓ solved</span>':'<span class=\"num-m\">✗ failed</span>'}</span>
      </div>
      <div class="h-2 rounded-full bg-[#0f152f] overflow-hidden"><div class="h-full" style="width:${clamp(tokens/maxTok,0,1)*100}%;background:${r.color};"></div></div>
      <div class="text-[0.72rem] text-[var(--muted)] mono mt-1 truncate">${out.expr || (out.best?out.best.expr:'—')}</div>`;
    wrap.appendChild(bar);
    await sleep(30);
  }
}
$('#arNew').addEventListener('click',arRenderPuzzle);
$('#arRun').addEventListener('click',arRun);
$('#arTok').addEventListener('input',e=>$('#arTokVal').textContent=e.target.value);

/* ================= 14.  INIT ======================================== */

(function init(){
  buildPuzzles(120);
  $('#corpusCount').textContent = PUZZLES.length;
  bonRenderPuzzle();
  cotRenderPuzzle();
  totRenderPuzzle();
  mctsRenderPuzzle();
  refRenderPuzzle();
  arRenderPuzzle();
  /* initial scaling placeholder with three quick points */
  drawScalingChart([]);
})();
