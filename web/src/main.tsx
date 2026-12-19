import Exp3 from "./Exp3";
import AuthResults from "./AuthResults";
import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';
import Clusters from './Clusters';
import TrainingResults from './TrainingResults';
import EventGraph from './EventGraph';
import EmbeddingClusters from './EmbeddingClusters';
type Outcome = 'TP' | 'FN' | 'FP' | 'TN';
type Group = { id: Outcome; label: string; count: number };
type Summary = { events: number; alerts: number; precision: number; recall: number; f1: number; false_alert_rate: number; groups: Group[]; note: string };
type Event = { input_line: number; timestamp: number; source_user: string; source_computer: string; destination_computer: string; event_category_id: number; redteam_match_for_evaluation: number; novelty_score: number; alert: number; outcome: Outcome };
type Pair = { source: string; destination: string; count: number };
async function get<T>(path: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal });
  if (!response.ok) throw new Error(`API error ${response.status}. Check the API server and saved results.`);
  return response.json();
}
const number = (n: number) => n.toLocaleString();
const percent = (n: number) => `${(n * 100).toFixed(2)}%`;
function OutcomeExplorer({development=false}:{development?:boolean}) {
  const base = development ? '/api/training' : '/api';
  const [summary, setSummary] = useState<Summary>();
  const [group, setGroup] = useState<Outcome | ''>('');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);
  const [events, setEvents] = useState<Event[]>([]);
  const [total, setTotal] = useState(0);
  const [pairs, setPairs] = useState<Pair[]>([]);
  const [selected, setSelected] = useState<Event>();
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    get<Summary>(`${base}/summary`, controller.signal).then(setSummary).catch(e => { if(e.name !== 'AbortError') setError(e.message); });
    return () => controller.abort();
  }, [refresh, base]);
  useEffect(() => {
    const controller = new AbortController(); setLoading(true); setError('');
    const timer = setTimeout(() => {
      const query = new URLSearchParams({ search, offset: String(page * 25), limit: '25' });
      if (group) query.set('outcome', group);
      Promise.all([get<{total: number; items: Event[]}>(`${base}/events?${query}`, controller.signal),
        get<{items: Pair[]}>(`${base}/connections${group ? `?outcome=${group}` : ''}`, controller.signal)])
        .then(([data, connections]) => { setEvents(data.items); setTotal(data.total); setPairs(connections.items); setLoading(false); })
        .catch(e => { if (e.name !== 'AbortError') { setError(e.message); setLoading(false); } });
    }, 180);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [group, search, page, refresh, base]);
  function choose(value: Outcome | '') { setGroup(value); setPage(0); setSelected(undefined); }
  return <div className="app">
    <aside><div className="brand"><span className="logo">D</span> DeepCASE</div><p className="eyebrow">EXPERIMENT 01</p><div className="nav-active">Classification explorer</div><div className="sidebar-note">GRU + GraphSAGE<br/>{development ? 'Development results' : 'Later-event evaluation'}<br/><strong>Read-only workspace</strong></div></aside>
    <main><header><div><p className="eyebrow">MODEL OBSERVABILITY / LANL</p><h1>From events to outcomes.</h1><p className="subtitle">Explore the final decisions of your DeepCASE experiment.</p></div><button onClick={() => setRefresh(v => v + 1)}>Refresh data</button></header>
      {error && <div className="error" role="alert">{error} <button onClick={() => setRefresh(v => v + 1)}>Retry</button></div>}
      {summary && <><section className="metrics">{[['Events evaluated', number(summary.events)], ['Precision', percent(summary.precision)], ['Recall', percent(summary.recall)], ['F1 score', percent(summary.f1)]].map(([label, value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}</section>
      <section className="panel"><div className="section-title"><div><h2>Classification groups</h2><p>Choose an outcome to inspect its events.</p></div><button onClick={() => choose('')} className={!group ? 'active' : ''}>All events</button></div><div className="groups">{summary.groups.map(g => <button key={g.id} className={`group ${g.id} ${group === g.id ? 'chosen' : ''}`} aria-pressed={group === g.id} onClick={() => choose(g.id)}><span className="badge">{g.id}</span><strong>{number(g.count)}</strong><span>{g.label}</span><small>{percent(g.count / summary.events)} of evaluated events</small></button>)}</div><div className="distribution" aria-label="Outcome proportions">{summary.groups.filter(g=>g.count>0).map(g => <div key={g.id} className={g.id} style={{width: `${g.count/summary.events*100}%`}} title={`${g.label}: ${g.count}`}/>)}</div><p className="note">{summary.note}</p></section></>}
      <section className="panel"><div className="section-title"><div><h2>Frequent host connections</h2><p>Top target pairs in {group || 'all groups'}. Independent of the event search.</p></div><span className="tag">Event counts</span></div><div className="connections">{pairs.map(p => <div key={`${p.source}-${p.destination}`}><span>{p.source} <b>→</b> {p.destination}</span><div className="bar"><i style={{width:`${p.count / (pairs[0]?.count || 1)*100}%`}}/></div><strong>{number(p.count)}</strong></div>)}</div><p className="note">These summarize target events, not the historical graph edges used by the model.</p></section>
      <section className="panel"><div className="section-title"><div><h2>Event explorer <span className="tag">{number(total)}</span></h2><p>Select an event to view its classification details.</p></div><input aria-label="Search events" placeholder="Search host, user, or auth row…" value={search} onChange={e => {setSearch(e.target.value);setPage(0);}}/></div>
      {loading ? <p role="status">Loading events…</p> : <div className="table-wrap"><table><thead><tr><th>Auth row</th><th>Source → destination</th><th>Time (s)</th><th>Novelty score</th><th>Decision</th><th>Outcome</th></tr></thead><tbody>{events.map(e => <tr key={e.input_line}><td><button className="link" onClick={()=>setSelected(e)}>{e.input_line}</button></td><td>{e.source_computer} → {e.destination_computer}</td><td>{e.timestamp}</td><td>{e.novelty_score.toFixed(3)}</td><td>{e.alert ? 'Alert' : 'No alert'}</td><td><span className={`pill ${e.outcome}`}>{e.outcome}</span></td></tr>)}</tbody></table>{!events.length && <p>No events match this selection.</p>}</div>}
      <footer><span>Page {page+1} of {Math.max(1,Math.ceil(total/25))}</span><div><button disabled={page===0 || loading} onClick={()=>setPage(p=>p-1)}>Previous</button><button disabled={(page+1)*25>=total || loading} onClick={()=>setPage(p=>p+1)}>Next</button></div></footer></section>
      <p className="note">{development ? 'These events were used to tune the alert threshold. They are not independent test results.' : 'Later-event evaluation from the same previously studied campaign. Nonmatches are sampled; these metrics do not describe all LANL activity.'}</p>
      {selected && <section className="detail panel" aria-label="Selected event"><div className="section-title"><h2>Event {selected.input_line}</h2><button onClick={()=>setSelected(undefined)}>Close details</button></div><dl>{Object.entries(selected).map(([key,value])=><React.Fragment key={key}><dt>{key.replaceAll('_',' ')}</dt><dd>{value}</dd></React.Fragment>)}</dl>{development && <EventGraph line={selected.input_line} base="/api/training/graphs"/>}</section>}
    </main></div>;
}
function App(){
 const [view,setView]=useState<'training'|'events'|'embeddings'|'clusters'|'outcomes'>('training');
 const [mode,setMode]=useState<string>();
 const [error,setError]=useState('');
 useEffect(()=>{const c=new AbortController();get<{review_mode:string}>('/api/config',c.signal).then(data=>setMode(data.review_mode)).catch(e=>{if(e.name!=='AbortError')setError(e.message);});return()=>c.abort();},[]);
 if(error)return <p role="alert" className="error">{error}</p>;
 if(!mode)return <p role="status">Loading workspace…</p>;
 if(mode==="exp3"||mode==="exp4"||mode==="exp5")return <Exp3/>;
 if(mode==="auth-only")return <AuthResults/>;
 return <><nav className="view-switch" aria-label="Experiment results"><button className={view==='training'?'active':''} onClick={()=>setView('training')}>EXP-1-GNN-Baseline training</button><button className={view==='events'?'active':''} onClick={()=>setView('events')}>EXP-1-GNN-Baseline events &amp; connections</button><button className={view==='embeddings'?'active':''} onClick={()=>setView('embeddings')}>Exploratory clusters</button>{mode==='hybrid'&&<><button className={view==='clusters'?'active':''} onClick={()=>setView('clusters')}>Hybrid interpreter clusters</button><button className={view==='outcomes'?'active':''} onClick={()=>setView('outcomes')}>Later-event baseline evaluation</button></>}</nav>{view==='training'?<TrainingResults/>:view==='events'?<OutcomeExplorer key="development" development/>:view==='embeddings'?<EmbeddingClusters/>:view==='clusters'?<Clusters/>:<OutcomeExplorer key="later"/>}</>;
}
createRoot(document.getElementById('root')!).render(<App/>);
