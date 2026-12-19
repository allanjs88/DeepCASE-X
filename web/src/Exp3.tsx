import {useEffect, useState} from 'react';
import './exp3.css';

type Group = {cid:number|null;status:string;size:number};
type Entry = {target:string;decision:string;reviewer:string;note:string;examples:number[];created:string};
type Revision = {run_id:string;revision:number};
type Summary = Revision & {run:string;experiment:string;device:string;best_epoch:number;
  groups:Group[];history:Entry[];frozen:string|null;sampled:number[];inherited:number|null};
type Row = {input_line:number;timestamp:number;user:string;source:string;destination:string;
  category:string;nll?:number;novelty?:number;confidence:number;context:[string,number][];cluster:number|null;
  status:string;origin:string;decision:string|null;pair:number[]};
type Page = Revision & {total:number;items:Row[]};

async function request<T>(base:string,path:string,body?:object,signal?:AbortSignal):Promise<T>{
  const res=await fetch(base+path,{signal,...(body?{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});
  const value=await res.json();
  if(!res.ok)throw new Error(typeof value.detail==='string'?value.detail:'Check the review fields.');
  return value;
}

const key=(g:Group)=>g.cid===null?g.status:'c'+g.cid;
const title=(g:Group)=>g.cid===null?g.status:'Cluster '+g.cid;
const risks=['benign','low','suspicious','malicious','mixed','defer'];

export default function Exp3({base='/api/training',embedded=false}:{base?:string;embedded?:boolean}={}){
  const Container=embedded?'div':'main';
  function api<T>(path:string,body?:object,signal?:AbortSignal){return request<T>(base,path,body,signal)}
  const [summary,setSummary]=useState<Summary>();
  const [page,setPage]=useState<Page>();
  const [group,setGroup]=useState('');
  const [offset,setOffset]=useState(0);
  const [examples,setExamples]=useState<number[]>([]);
  const [reviewer,setReviewer]=useState('');
  const [decision,setDecision]=useState('');
  const [note,setNote]=useState('');
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const [message,setMessage]=useState('');
  const future=group==='future';
  function clear(){setExamples([]);setDecision('');setNote('')}
  function select(next:string){setGroup(next);setOffset(0);setPage(undefined);clear();setMessage('')}
  useEffect(()=>{
    api<Summary>('').then(s=>{setSummary(s);if(s.groups.length)setGroup(key(s.groups.find(g=>g.cid!==null)??s.groups[0]))}).catch(e=>setError(e.message));
  },[]);
  useEffect(()=>{
    if(!summary||!group)return;
    const ctrl=new AbortController();
    setPage(undefined);
    api<Page>('/events?offset='+offset+'&'+(future?'phase=future':'group='+group),undefined,ctrl.signal)
      .then(p=>{if(p.run_id!==summary.run_id||p.revision!==summary.revision)throw new Error('Review changed. Reload to continue.');setPage(p)})
      .catch(e=>{if(!ctrl.signal.aborted)setError(e.message)});
    return ()=>ctrl.abort();
  },[summary,group,offset,future]);
  if(!summary)return <p role="status">{error||'Loading review…'}</p>;
  const s=summary;
  const latest=new Map(s.history.map(r=>[r.target,r.decision]));
  const active=s.groups.find(g=>key(g)===group);
  const clustered=active?.cid!=null;
  const clusters=s.groups.filter(g=>g.cid!==null);
  const covered=clusters.reduce((sum,g)=>sum+g.size,0);
  async function submit(freeze:boolean){
    if(freeze&&!window.confirm('Permanently lock all decisions for this run and open the later events? Unreviewed clusters will remain unscored.'))return;
    const revision={run_id:s.run_id,revision:s.revision};
    setBusy(true);setError('');setMessage('');
    try{
      await api(freeze?'/freeze':'/review',freeze?revision:{...revision,examples,reviewer,decision,note});
      const updated=await api<Summary>('');
      setSummary(updated);clear();
      if(freeze)select('future');
      setMessage(freeze?'Review locked. Later events are available.':'Decision saved.');
    }catch(e){setError(String(e))}finally{setBusy(false)}
  }
  return <Container className="exp3">
    {embedded?<p>{s.experiment==='EXP-2'?'Only flagged events enter review. Higher NLL means a less expected event.':s.experiment==='EXP-1'?'Exploratory embedding clusters from the saved baseline.':(s.experiment.startsWith('EXP-6')?'One-minute preview · Day 36, seconds 3,024,000–3,024,059 · Best epoch '+s.best_epoch+'. Later events cover the first minute of day 46. ':'')+'Confidence measures how well the model explains the event. You assign risk.'}</p>:<>
    <p className="eyebrow">{s.run} · {s.device.toUpperCase()} · Best epoch {s.best_epoch}</p>
    <h1>{s.experiment}</h1>
    <p>Every sampled sequence enters the attention query. Confidence measures how well the model explains the event. The analyst assigns risk.</p></>}
    <section className="metrics">
      {Object.entries({'Review events':s.sampled[2],'Clustered':covered,'Individual referrals':s.sampled[2]-covered,
        ...(s.sampled[3]?{'Later events scored':s.frozen?s.inherited+' / '+s.sampled[3]:'Locked'}:{'Clusters':clusters.length})}).map(([label,v])=>
        <div key={label}><span>{label}</span><strong>{v}</strong></div>)}
    </section>
    {error&&<p role="alert" className="error">{error}</p>}
    <section className="panel">
      <div className="section-title"><h2>Review queues</h2>
        {!s.sampled[3]?null:s.frozen?<button onClick={()=>select('future')}>View later events</button>:
        <button disabled={busy||!s.revision} onClick={()=>submit(true)}>Freeze review and evaluate</button>}</div>
      <div className="choices">{s.groups.map(g=><button key={key(g)} disabled={busy}
        aria-pressed={group===key(g)} onClick={()=>select(key(g))}>
        {title(g)} · {g.size} {latest.get(key(g))}</button>)}</div>
      <details><summary>Decision history ({s.revision})</summary>
        {[...s.history].reverse().map(r=><p key={r.created}>{r.created} · {r.reviewer} · {r.target} · {r.decision} · Rows {r.examples.join(', ')} · {r.note}</p>)}</details>
    </section>
    <section className="panel">
      <h2>{future?'Later events':active&&title(active)}</h2>
      {!s.frozen&&<><p>{clustered?'Select inspected examples. The decision applies to this entire cluster.':'Choose one referral for individual review.'} Mixed and deferred decisions assign no risk.</p>
        <div className="choices">
          <input aria-label="Reviewer" placeholder="Reviewer" maxLength={100} value={reviewer} onChange={e=>setReviewer(e.target.value)}/>
          <select aria-label="Decision" value={decision} onChange={e=>setDecision(e.target.value)}>
            <option value="">Choose decision</option>{risks.map((r,i)=><option key={r} value={r}>{i<4?i+' · ':''}{r}</option>)}</select>
          <input aria-label="Review notes" placeholder="Review notes" maxLength={2000} value={note} onChange={e=>setNote(e.target.value)}/>
          <button disabled={busy||!examples.length||!decision||!reviewer.trim()} onClick={()=>submit(false)}>Save {clustered?'cluster':'event'} decision ({examples.length})</button>
        </div></>}
      <p role="status">{message}</p>
      <div className="table-wrap"><table><thead><tr>{['Auth row','Time (s)','User and connection','Category and context',s.experiment==='EXP-2'?'NLL':s.experiment==='EXP-1'?'Novelty':'Confidence','Review'].map(h=><th key={h}>{h}</th>)}</tr></thead>
      <tbody>{page?.items.map(r=><tr key={r.input_line}><td><label>{!s.frozen&&<input type="checkbox" checked={examples.includes(r.input_line)}
        disabled={busy} onChange={e=>setExamples(e.target.checked?(clustered?[...examples,r.input_line]:[r.input_line]):examples.filter(x=>x!==r.input_line))}/>} {r.input_line}</label></td>
        <td>{r.timestamp}</td><td>{r.user}<br/>{r.source} → {r.destination}</td>
        <td>{r.category}{r.context&&<details><summary>Source history ({r.context.length})</summary>
          {r.context.map(([name,weight],i)=><div key={i}>{name} · {weight.toFixed(3)}</div>)}
          <p>Prior pair events {Math.round(Math.expm1(r.pair[0]))} · Users {Math.round(Math.expm1(r.pair[1]))} · Failures {(100*r.pair[2]).toFixed(1)}%</p></details>}</td>
        <td>{r.nll?.toFixed(3)??r.novelty?.toFixed(3)??(100*r.confidence).toFixed(2)+'%'}</td>
        <td>{r.cluster===null?r.status:'Cluster '+r.cluster}<br/>{r.decision||'Unscored'} · {r.origin}</td></tr>)}</tbody></table></div>
      <div className="choices"><button disabled={!offset} onClick={()=>setOffset(offset-25)}>Previous</button>
        {page&&<span>{offset+1}–{offset+page.items.length} of {page.total}</span>}
        <button disabled={!page||offset+25>=page.total} onClick={()=>setOffset(offset+25)}>Next</button></div>
    </section>
  </Container>
}
