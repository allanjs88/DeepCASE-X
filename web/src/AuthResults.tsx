import {useEffect, useState} from 'react';

type Summary = {
  experiment_name:string; run:string; device:string; best_epoch:number;
  evaluated:number; flagged:number; threshold:number; silhouette:number|null;
  flag_rate:number; calibration_rate:number; cluster_count:number; noise:number;
  history:{epoch:number;training_nll:number;calibration_nll:number}[];
};
type Row = {input_line:number;timestamp:number;user:string;source:string;destination:string;
  category:string;nll:number;cluster:number|null};
type Group = {id:number;count:number};
type Pair = {source:string;destination:string;count:number};

async function read<T,>(path:string,signal:AbortSignal):Promise<T>{
  const response=await fetch('/api/training'+path,{signal});
  const data=await response.json();
  if(!response.ok)throw new Error(data.detail || response.statusText);
  return data;
}

export default function AuthResults(){
  const [summary,setSummary]=useState<Summary>();
  const [groups,setGroups]=useState<Group[]>([]);
  const [pairs,setPairs]=useState<Pair[]>([]);
  const [filter,setFilter]=useState('flagged=true');
  const [search,setSearch]=useState('');
  const [offset,setOffset]=useState(0);
  const [page,setPage]=useState<{items:Row[];total:number}>();
  const [error,setError]=useState('');
  useEffect(()=>{
    const c=new AbortController();
    Promise.all([read<Summary>('',c.signal),read<{groups:Group[]}>('/clusters',c.signal)])
      .then(([s,g])=>{setSummary(s);setGroups(g.groups)})
      .catch(e=>{if(!c.signal.aborted)setError(e.message)});
    return ()=>c.abort();
  },[]);
  useEffect(()=>{
    const c=new AbortController();
    read<{items:Pair[]}>('/connections?'+filter,c.signal).then(d=>setPairs(d.items))
      .catch(e=>{if(!c.signal.aborted)setError(e.message)});
    return ()=>c.abort();
  },[filter]);
  useEffect(()=>{
    const c=new AbortController();
    setPage(undefined);
    read<{items:Row[];total:number}>(`/events?${filter}&offset=${offset}&search=${encodeURIComponent(search)}`,c.signal)
      .then(setPage).catch(e=>{if(!c.signal.aborted)setError(e.message)});
    return ()=>c.abort();
  },[filter,offset,search]);
  if(error)return <p role="alert" className="error">{error}</p>;
  if(!summary)return <p role="status">Loading authentication results…</p>;
  const s=summary;
  const options=[['','All events',s.evaluated],['flagged=true','Flagged',s.flagged],
    ...groups.map(g=>['cluster_id='+g.id,'Cluster '+g.id,g.count] as const),
    ['cluster_id=-1','Isolated',s.noise]] as const;
  return <main style={{margin:'auto'}}>
    <header><div><p className="eyebrow">{s.run} · {s.device.toUpperCase()}</p>
    <h1>{s.experiment_name}</h1><p>Remote logons scored without attack labels. A flag means the event was unexpected in context.</p></div></header>
    <section className="metrics">{[['Evaluated',s.evaluated.toLocaleString()],['Flagged',s.flagged+' ('+(100*s.flag_rate).toFixed(2)+'%)'],['DBSCAN clusters',s.cluster_count],['Isolated',s.noise]].map(([label,value])=>
      <div key={label}><span>{label}</span><strong>{value}</strong></div>)}</section>
    <details className="panel"><summary>Training history · Best epoch {s.best_epoch}</summary>
      <table><thead><tr><th>Epoch</th><th>Training NLL</th><th>Validation NLL</th></tr></thead>
      <tbody>{s.history.map(h=><tr key={h.epoch}><td>{h.epoch}{h.epoch===s.best_epoch?' (best)':''}</td><td>{h.training_nll.toFixed(5)}</td><td>{h.calibration_nll.toFixed(5)}</td></tr>)}</tbody></table>
    </details>
    <section className="panel"><h2>Event groups</h2>
      <p>Negative log-likelihood (NLL) above {s.threshold.toFixed(5)} triggered a flag. Calibration flag rate {(100*s.calibration_rate).toFixed(3)}%. Silhouette excluding isolated events {s.silhouette?.toFixed(3)??'unavailable'}.</p>
      <div style={{display:'flex',flexWrap:'wrap',gap:8}}>{options.map(([key,label,count])=>
        <button key={key} aria-pressed={filter===key} style={filter===key?{background:'#12665e',color:'white'}:{}}
          onClick={()=>{setFilter(key);setOffset(0);setSearch('')}}>{label} · {count}</button>)}</div>
      <h3>Top connections in this group</h3>
      <div style={{display:'flex',flexWrap:'wrap',gap:12}}>{pairs.map(p=><span key={p.source+'-'+p.destination}>{p.source} → {p.destination} ({p.count})</span>)}</div>
    </section>
    <section className="panel"><div className="section-title"><h2>Events · {page?.total??'…'}</h2>
      <input aria-label="Search events" placeholder="User, host, category or row" maxLength={100} value={search} onChange={e=>{setSearch(e.target.value);setOffset(0)}}/></div>
      <div className="table-wrap"><table><thead><tr>{['Auth row','Time (s)','User','Source → destination','Category','NLL','Group'].map(h=><th key={h}>{h}</th>)}</tr></thead>
      <tbody>{page?.items.map(r=><tr key={r.input_line}><td>{r.input_line}</td><td>{r.timestamp}</td><td>{r.user}</td><td>{r.source} → {r.destination}</td><td style={{whiteSpace:'normal',overflowWrap:'anywhere'}}>{r.category}</td><td>{r.nll.toFixed(5)}</td><td>{r.cluster===null?'Unflagged':r.cluster===-1?'Isolated':r.cluster}</td></tr>)}</tbody></table></div>
      <button disabled={!offset} onClick={()=>setOffset(offset-25)}>Previous</button> Page {offset/25+1} <button disabled={!page||offset+25>=page.total} onClick={()=>setOffset(offset+25)}>Next</button>
    </section>
  </main>;
}
