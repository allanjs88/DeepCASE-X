import Exp3 from '../src/Exp3'
import {useState,useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import './style.css'

type Epoch={epoch:number;training_nll:number;validation_nll?:number;calibration_nll?:number}
type Run={base:string|null;exp:number;name:string;best:number|null;history:Epoch[];groups:[number,number][];metrics:Record<string,number|null>}
type Live={base:string|null;id:string;epoch:number;epochs:number;phase:string;fit:number;validation:number;hours:number;seen:number;nll:number|null;updated:number;minutes:number[];series:[string,number,number][];history:Epoch[];training_nll:number|null}
type Host={id:number;label:string;features:number[];tokens:string[]}
type Graph={nodes:Host[];edges:[number,number,number][];source:number;destination:number;category:string;timestamp:number;line:number;minute:number;row:number;total:number;batch:number}
const fmt=(x:number)=>x.toLocaleString('en-US')
const compact=(x:number)=>Intl.NumberFormat('en',{notation:'compact',maximumFractionDigits:1}).format(x)
const val=(v:number|null|undefined)=>v==null?'—':v.toFixed(4)
const titles=['','GNN baseline','Auth only','Semi-supervised GNN','Continuous review','Full window','Training coverage']
async function get<T>(url:string,signal?:AbortSignal):Promise<T>{
 const r=await fetch('/api/'+url,{signal,cache:'no-store'})
 if(!r.ok)throw new Error((await r.json()).detail||r.statusText)
 return r.json()
}

function Curve({data,labels}:{data:number[][];labels:string[]}){
 const all=data.flat().filter(Number.isFinite)
 if(!all.length)return <p>No loss measurements saved yet.</p>
 const min=Math.min(...all),max=Math.max(...all),span=max-min||.001
 const x=(i:number)=>70+i*780/Math.max(1,labels.length-1)
 const y=(n:number)=>23+140*(max-n)/span
 return <svg viewBox="0 0 890 207" className="curve" aria-label="Negative log-likelihood trend" role="img">
 {[0,1,2,3,4].map(i=><g key={i}><line x1="70" x2="850" y1={23+i*35} y2={23+i*35} stroke="#dfe7eb"/><text x="58" y={28+i*35} textAnchor="end">{(max-i*span/4).toFixed(3)}</text></g>)}
 {data.map((set,k)=><g key={k} fill={k?'#6457c6':'#008576'}>
 <polyline fill="none" stroke={k?'#6457c6':'#008576'} strokeWidth="2.8" points={set.map((v,i)=>x(i)+','+y(v)).join(' ')}/>
 {set.map((n,i)=><circle key={i} cx={x(i)} cy={y(n)} r={set.length<22||i===set.length-1?4:2}><title>{labels[i]} · NLL {val(n)}</title></circle>)}</g>)}
 {labels.map((l,i)=>i%Math.ceil(labels.length/6)===0&&<text key={i} x={x(i)} y="190" textAnchor="middle">{l}</text>)}
 </svg>
}

function Epochs({rows}:{rows:Epoch[]}){
 if(!rows.length)return null
 return <section><div className="bar"><h2>Completed epochs</h2><span><b>● Training</b>　<em>● Validation</em></span></div>
 <Curve data={[rows.map(e=>e.training_nll),rows.map(e=>e.validation_nll??e.calibration_nll!)]} labels={rows.map(e=>'E'+e.epoch)}/>
 <details><summary>Exact loss values</summary><table><thead><tr><th>Epoch</th><th>Training NLL</th><th>Validation NLL</th></tr></thead><tbody>{rows.map(e=><tr key={e.epoch}><td>{e.epoch}</td><td>{val(e.training_nll)}</td><td>{val(e.validation_nll??e.calibration_nll)}</td></tr>)}</tbody></table></details></section>
}

function Views({base,children,pending=false}:{base:string|null;children:React.ReactNode;pending?:boolean}){
 const [review,setReview]=useState(false)
 return <><nav className="views" aria-label="Experiment view">
 <button aria-pressed={!review} onClick={()=>setReview(false)}>Training results</button>
 <button aria-pressed={review} onClick={()=>setReview(true)}>Clusters &amp; classification</button>
 </nav>{!review?children:base?<Exp3 key={base} base={base} embedded/>:<section><h2>{pending?'Training in progress':'No cluster export'}</h2><p>{pending?'Review becomes available after training and cluster generation.':'This run has no saved event assignments. Select a run with clusters.'}</p></section>}</>
}
function Archive({runs,exp}:{runs:Run[];exp:number}){
 const list=runs.filter(r=>r.exp===exp)
 const [index,set]=useState(0)
 const run=list[index]
 if(!run)return <p>No completed runs found.</p>
 return <>
 <section><label>Saved run　<select value={index} onChange={e=>set(+e.target.value)}>{list.map((r,i)=><option key={i} value={i}>{r.name}{r.base?" · clusters":""}</option>)}</select></label></section>
 <Views base={run.base}><section><div className="stats">{Object.entries(run.metrics).map(([key,v])=><div key={key}>{key}<strong>{v===null?'—':Number.isInteger(v)?fmt(v):val(v)}</strong></div>)}</div>
 <p>{run.best?'Selected epoch '+run.best:'No training history in this export'} · {exp===1?'Labeled validation metrics':exp===2?'Anomaly clustering on flagged events':'Saved review groups before analyst scoring'}</p></section>
 <Epochs rows={run.history}/>
 {run.groups.length>0&&<section><h2>Cluster sizes</h2>{run.groups.map(([id,count])=><div className="group" key={id}><span>Cluster {id}</span><progress value={count} max={Math.max(...run.groups.map(g=>g[1]))}/><strong>{fmt(count)}</strong></div>)}</section>}
 </Views>
 </>
}

function Diagram({g}:{g:Graph}){
 const [id,select]=useState(g.source)
 const node=g.nodes[id]
 const positions=g.nodes.map((_,i)=>{const a=i*2*Math.PI/g.nodes.length+Math.PI
 return [350+266*Math.cos(a),220+174*Math.sin(a)]})
 function path(a:number,b:number){
 const [x,y]=positions[a],[u,v]=positions[b],dx=u-x,dy=v-y,d=Math.hypot(dx,dy)
 return 'M'+(x+dx/d*22)+' '+(y+dy/d*22)+' Q '+((x+u)/2-dy*.09)+' '+((y+v)/2+dx*.09)+' '+(u-dx/d*29)+' '+(v-dy/d*29)
 }
 return <>
 <div className="event"><b>{g.nodes[g.source].label} → {g.nodes[g.destination].label}</b>　{g.category.split('|').join(' · ')}</div>
 <div className="split"><div>
 <svg viewBox="0 0 700 455" className="net" role="group" aria-label="Historical directed graph">
 <defs>{['#8d9fad','#d96918','#008576'].map((color,i)=><marker key={i} id={'arrow'+i} markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill={color}/></marker>)}</defs>
 {g.edges.map(([a,b,count],i)=>{const active=a===id||b===id;return <path key={i} d={path(a,b)} fill="none" stroke={active?'#008576':'#8d9fad'} opacity={active?1:.58} strokeWidth="2" markerEnd={active?'url(#arrow2)':'url(#arrow0)'}><title>{g.nodes[a].label} → {g.nodes[b].label} · {count} prior events</title></path>})}
 <path d={path(g.source,g.destination)} fill="none" stroke="#d96918" strokeWidth="3" strokeDasharray="7 5" markerEnd="url(#arrow1)"/>
 {g.nodes.map((h,i)=><g key={i} transform={'translate('+positions[i].join(' ')+')'} role="button" tabIndex={0} aria-label={'Inspect '+h.label} onClick={()=>select(i)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' ')select(i)}}>
 <circle r="21" stroke={i===id?'#008576':'#849bb0'} strokeWidth="2" fill={i===id?'#008576':'#f0f5fa'}/>
 <text textAnchor="middle" y="5" fill={i===id?'white':'#27465a'}>{i===g.source?'S':i===g.destination?'D':i}</text>
 <text textAnchor="middle" y="38" stroke="white" strokeWidth="4" paintOrder="stroke" fill="#233d53">{h.label}</text></g>)}
 </svg>
 <p>Solid arrows show prior connections in the preceding 300 seconds. <span className="orange">Dashed orange</span> marks the target, excluded from history. Select a host to highlight its connections.</p>
 </div><div className="inspector">
 <small>{id===g.source?'Source':id===g.destination?'Destination':'Neighbor'} host</small>
 <h2>{node.label}</h2>
 <div className="features">{['Outgoing events','Incoming events','Destinations','Sources'].map((k,i)=><div key={k}>{k}<strong>{fmt(node.features[i])}</strong></div>)}</div>
 <h3>GRU sequence · {node.tokens.length}/10</h3>
 <p>Oldest to newest · padding hidden</p>
 {node.tokens.length===0&&<p>No recent outgoing events.</p>}
 {node.tokens.map((t,i)=><div className="token" key={i}>{i+1}　{t.split('|').join(' · ')}</div>)}
 </div></div>
 </>
}

function Explorer({run}:{run:Live}){
 const [minute,setMinute]=useState(run.minutes[0])
 const [row,setRow]=useState<number>()
 const [graph,setGraph]=useState<Graph>()
 const [error,setError]=useState('')
 useEffect(()=>{
 const c=new AbortController()
 setError('');setGraph(undefined)
 get<Graph>('graph/'+run.id+'?minute='+minute+(row===undefined?'':'&row='+row),c.signal)
 .then(setGraph).catch(e=>{if(!c.signal.aborted)setError(e.message)})
 return ()=>c.abort()
 },[minute,row,run.id])
 return <section><div className="bar"><h2>Training graph · EXP-6{run.id}</h2>
 <button onClick={()=>{setMinute(run.minutes[0]);setRow(undefined)}}>Latest saved block</button></div>
 <div className="tools"><label>Training block　<select value={minute} onChange={e=>{setMinute(+e.target.value);setRow(undefined)}}>
 {Array.from(new Set([...run.minutes,minute])).map(m=><option key={m} value={m}>Minute {fmt(m)}</option>)}</select></label>
 {graph&&<><button disabled={!graph.row} onClick={()=>setRow(graph.row-1)}>← Previous</button>
 <form onSubmit={e=>{e.preventDefault();setRow(Number(new FormData(e.currentTarget).get('position'))-1)}}><input aria-label="Event within block" key={graph.row} name="position" type="number" min={1} required max={graph.total} defaultValue={graph.row+1}/> / {fmt(graph.total)} <button>Go</button></form>
 <button disabled={graph.row+1===graph.total} onClick={()=>setRow(graph.row+1)}>Next →</button></>}</div>
 {error&&<p role="alert">{error}</p>}
 {graph?<><p>Auth row {fmt(graph.line)} · Time {fmt(graph.timestamp)} s · Batch {graph.batch} · {graph.nodes.length} hosts · {graph.edges.length} directed edges</p><Diagram key={graph.line} g={graph}/></>:!error&&<p>Reading graph from the training cache…</p>}
 </section>
}

function Monitor({live}:{live:Live[]}){
 const [choice,choose]=useState('A')
 const run=live.find(r=>r.id===choice)??live[0]
 if(!run)return <p>Waiting for checkpoints…</p>
 const stage=run.phase==='complete'?'validation':run.phase
 const trend=run.series.filter(r=>r[0]===stage)
 return <>
 <div className="cards">{live.map(r=>{
 const total=r.phase==='fit'?r.fit:r.validation
 const done=r.phase==='complete'
 const percent=done?100:r.seen/total*100
 const stale=Date.now()/1000-r.updated>180
 return <button className="card" key={r.id} aria-pressed={r.id===run.id} onClick={()=>choose(r.id)}>
 <div className="bar"><b>EXP-6{r.id}</b><small>{r.hours===41?'41 hours':r.hours/24+' days'}</small></div>
 <strong>{done?'Complete':r.phase==='fit'?'Training':'Validation'} <span>{percent.toFixed(1)}%</span></strong>
 <progress max={100} value={percent}/>
 <div>{done?'Finished':fmt(r.seen)+' / '+fmt(total)+' events'}</div>
 <p>Epoch {r.epoch}/{r.epochs} · Mean NLL {val(r.nll)}</p>
 <span className={stale&&!done?'orange':''}>{stale&&!done?'No recent update · ':''}Saved {new Date(r.updated*1000).toLocaleTimeString()}</span></button>})}</div>
 <Views base={run.base} pending={run.phase!=="complete"}><section><div className="bar"><h2>EXP-6{run.id} · {stage==='fit'?'Training':'Validation'} loss</h2><small>Epoch {run.epoch}</small></div>
 <p>Running mean negative log-likelihood (NLL) by events processed in this phase. Lower is better.{run.training_nll!=null?' Completed training NLL '+val(run.training_nll)+'.':''}</p>
 <Curve data={[trend.map(r=>r[2])]} labels={trend.map(r=>compact(r[1]))}/></section>
 {run.minutes.length>0&&<Explorer key={run.id} run={run}/>}
 <Epochs rows={run.history}/>
 </Views>
 </>
}

function App(){
 const [live,setLive]=useState<Live[]>([])
 const [runs,setRuns]=useState<Run[]>([])
 const [exp,setExp]=useState(6)
 const [error,setError]=useState('')
 const [archiveError,setArchiveError]=useState('')
 useEffect(()=>{
 const poll=()=>get<Live[]>('live').then(d=>{setLive(d);setError('')}).catch(e=>setError(e.message))
 poll()
 const timer=setInterval(poll,15000)
 get<Run[]>('archive').then(setRuns).catch(e=>setArchiveError(e.message))
 return ()=>clearInterval(timer)
 },[])
 return <><header><div className="wrap"><strong>DeepCASE<span> / </span>Experiment monitor</strong><small>LOCAL · ANALYST REVIEW</small></div></header>
 <main className="wrap"><nav>{[1,2,3,4,5,6].map(i=><button key={i} aria-pressed={exp===i} onClick={()=>setExp(i)}>EXP-{i}</button>)}</nav>
 <div className="bar"><h1>{titles[exp]}</h1><span>{exp===6?'Refreshes every 15 seconds':'Saved results'}</span></div>
 {(exp===6?error:archiveError)&&<p role="alert">{exp===6?error:archiveError}</p>}
 {exp===6?<Monitor live={live}/>:<Archive runs={runs} exp={exp} key={exp}/>}</main></>
}
createRoot(document.getElementById('root')!).render(<App/>)
