import { useEffect, useState } from 'react';
type Epoch = {epoch: number; training_nll: number; validation_nll: number};
type Result = {
  experiment: string; run: string; source: string; status: string;
  training_seconds: number | null; billable_seconds: number | null;
  plot_available: boolean; note: string;
  metrics: {validation_precision: number; validation_recall: number; validation_f1: number;
    false_alert_rate: number; threshold: number; tp: number; fp: number; fn: number; tn: number;
    best_epoch: number; history: Epoch[]; smoke_run: boolean; device: string; batch_size: number};
};
const percent = (n: number) => `${(n * 100).toFixed(2)}%`;
export default function TrainingResults() {
  const [result, setResult] = useState<Result>();
  const [error, setError] = useState('');
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    const controller = new AbortController(); setError(''); setResult(undefined);
    fetch('/api/training', {signal: controller.signal}).then(async response => {
      if (!response.ok) throw new Error('Training results are unavailable. Check the configured run and try again.');
      return response.json();
    }).then(setResult).catch(e => {if(e.name !== 'AbortError') setError(e.message);});
    return () => controller.abort();
  }, [refresh]);
  const m = result?.metrics;
  return <div className="app"><aside><div className="brand"><span className="logo">D</span> DeepCASE</div><p className="eyebrow">EXPERIMENT 01</p><div className="nav-active">Training results</div><div className="sidebar-note">GRU + GraphSAGE<br/>Saved run review</div></aside><main>
    <header><div><p className="eyebrow">EXPERIMENT RESULTS</p><h1>EXP-1-GNN-Baseline training</h1><p className="subtitle">Review training history and development alert metrics.</p></div><button onClick={() => setRefresh(v => v + 1)}>Refresh results</button></header>
    {error && <p className="error" role="alert">{error}</p>}
    {!result && !error && <p role="status">Loading training results…</p>}
    {result && m && <>
      <section className="panel"><h2>Current run</h2><p style={{overflowWrap:'anywhere'}}>{result.run}</p><p>{result.source} · {result.status} · {m.device} · Batch size {m.batch_size}</p><p>{m.history.length} epochs completed · Selected epoch {m.best_epoch}</p>{result.training_seconds !== null && <p>Training: {result.training_seconds} seconds{result.billable_seconds !== null && ` · Billable training: ${result.billable_seconds} seconds`}</p>}</section>
      {m.smoke_run && <p className="error">Smoke test: limited training. Do not treat this as a full experiment.</p>}
      <section className="metrics">{[['Development events', (m.tp+m.fp+m.fn+m.tn).toLocaleString()], ['Precision', percent(m.validation_precision)], ['Recall', percent(m.validation_recall)], ['F1', percent(m.validation_f1)]].map(([label,value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}</section>
      <section className="panel"><h2>Development decisions</h2><p className="note">{result.note}</p><div className="table-wrap"><table><thead><tr><th>Recorded label</th><th>No alert</th><th>Alert</th></tr></thead><tbody><tr><th>Known attack</th><td>{m.fn} missed (FN)</td><td>{m.tp} detected (TP)</td></tr><tr><th>Nonmatch</th><td>{m.tn} (TN)</td><td>{m.fp} false alerts (FP)</td></tr></tbody></table></div><p>False-alert rate: {percent(m.false_alert_rate)} · Novelty threshold: {m.threshold.toFixed(6)}</p><p className="note">These outcome groups are not learned clusters or SOC-assigned tags.</p></section>
      <section className="panel"><h2>Training history</h2><p>Lower negative log-likelihood (NLL) is better. Calibration loss selects the saved checkpoint.</p>{result.plot_available && <img src={`/api/training/plot?refresh=${refresh}`} alt="Training and calibration loss by epoch, with development confusion matrix" style={{width:'100%',height:'auto'}}/>}<div className="table-wrap"><table><thead><tr><th>Epoch</th><th>Training NLL</th><th>Calibration NLL</th><th>Checkpoint</th></tr></thead><tbody>{m.history.map(row => <tr key={row.epoch}><td>{row.epoch}</td><td>{row.training_nll.toFixed(6)}</td><td>{row.validation_nll.toFixed(6)}</td><td>{row.epoch === m.best_epoch ? 'Selected' : ''}</td></tr>)}</tbody></table></div></section>
    </>}
  </main></div>;
}
