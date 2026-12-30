import React, { useEffect, useMemo, useState } from 'react';
import {
  ResponsiveContainer, BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
} from 'recharts';
import {
  Ship, GitCompare, Layers, UserCheck, Database, Upload, Play, Cpu, AlertTriangle,
} from 'lucide-react';
import type {
  DatasetPayload, ExperimentsPayload, FullGridPayload, ModelSlotState,
  RunResult, SavedModelEntry, SavedModelsPayload,
} from './ml/types';
import {
  getSplits, trainKnn, trainNeural, evaluateCheckpoint, computeRocCurve,
} from './ml/engine';
import { computeVerdict } from './ml/verdict';
import { ModelConfigCard, applyPreset } from './components/ModelConfigCard';
import { VerdictPanel } from './components/VerdictPanel';
import { ConfusionMatrix } from './components/ConfusionMatrix';
import { ImportModal } from './components/ImportModal';
import { AllCombinationsTab } from './components/AllCombinationsTab';
import { PredictorTab } from './components/PredictorTab';
import { ExplorerTab } from './components/ExplorerTab';

const STORAGE_KEY = 'titanic_ml_studio_imported_v2';

function makeDefaultState(presetKey: string): ModelSlotState {
  return applyPreset({
    family: 'knn',
    savedPreset: null,
    knn: { k: 11, metric: 'manhattan', kMethod: 'manual', preproc: { missing: 'M3', encoding: 'E3', scaling: 'S2' } },
    neural: { variant: 'mlp3', hiddenNeurons: 3, mlpActivation: 'relu', singleActivation: 'Leaky ReLU', lr: 0.5, epochs: 300, threshold: 0.5, seed: 42, preproc: { missing: 'M1', encoding: 'E3', scaling: 'S3' } },
  }, presetKey);
}

function stateSig(s: ModelSlotState): string {
  if (s.savedPreset) return `saved:${s.savedPreset}`;
  return s.family === 'knn' ? `live:knn:${JSON.stringify(s.knn)}` : `live:nn:${JSON.stringify(s.neural)}`;
}

function runModel(
  dataset: DatasetPayload,
  savedBundle: SavedModelsPayload,
  importedModels: Record<string, SavedModelEntry>,
  state: ModelSlotState
): RunResult {
  if (state.savedPreset) {
    if (importedModels[state.savedPreset]) return evaluateCheckpoint(dataset, importedModels[state.savedPreset], true);
    if (savedBundle.models[state.savedPreset]) return evaluateCheckpoint(dataset, savedBundle.models[state.savedPreset], false);
  }
  return state.family === 'knn' ? trainKnn(dataset, state.knn) : trainNeural(dataset, state.neural);
}

function mergeLossCurves(a?: number[], b?: number[], maxPts = 140) {
  const len = Math.max(a?.length || 0, b?.length || 0);
  if (!len) return [];
  const step = Math.max(1, Math.floor(len / maxPts));
  const out: Array<{ epoch: number; lossA?: number; lossB?: number }> = [];
  for (let i = 0; i < len; i += step) {
    out.push({
      epoch: i + 1,
      lossA: a && i < a.length ? Number(a[i].toFixed(5)) : undefined,
      lossB: b && i < b.length ? Number(b[i].toFixed(5)) : undefined,
    });
  }
  return out;
}

function mergeRocData(modelA: RunResult, modelB: RunResult, split: 'val' | 'test') {
  const yA = split === 'test' ? modelA.testY : modelA.valY;
  const sA = split === 'test' ? modelA.testScores : modelA.valScores;
  const yB = split === 'test' ? modelB.testY : modelB.valY;
  const sB = split === 'test' ? modelB.testScores : modelB.valScores;
  const cA = modelA.supportsScore ? computeRocCurve(yA, sA) : [];
  const cB = modelB.supportsScore ? computeRocCurve(yB, sB) : [];
  const grid = Array.from({ length: 21 }, (_, i) => Number((i * 0.05).toFixed(2)));
  const interp = (curve: Array<{ fpr: number; tpr: number }>, fpr: number) => {
    if (!curve.length) return undefined;
    let best = 0;
    for (const pt of curve) if (pt.fpr <= fpr + 1e-9 && pt.tpr > best) best = pt.tpr;
    return Number((best * 100).toFixed(1));
  };
  return grid.map((fpr) => ({
    fpr: `${(fpr * 100).toFixed(0)}%`,
    modelA: cA.length ? interp(cA, fpr) : undefined,
    modelB: cB.length ? interp(cB, fpr) : undefined,
    random: Number((fpr * 100).toFixed(1)),
  }));
}

export function App() {
  const [dataset, setDataset] = useState<DatasetPayload | null>(null);
  const [savedBundle, setSavedBundle] = useState<SavedModelsPayload | null>(null);
  const [experiments, setExperiments] = useState<ExperimentsPayload | null>(null);
  const [fullGrid, setFullGrid] = useState<FullGridPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [tab, setTab] = useState<'compare' | 'combos' | 'predict' | 'explore'>('compare');
  const [split, setSplit] = useState<'test' | 'val'>('test');
  const [policyId, setPolicyId] = useState('balanced');

  const [importedModels, setImportedModels] = useState<Record<string, SavedModelEntry>>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch { return {}; }
  });
  const [importOpen, setImportOpen] = useState(false);
  const [importTargetSlot, setImportTargetSlot] = useState<'a' | 'b' | null>(null);

  const [stateA, setStateA] = useState<ModelSlotState>(() => makeDefaultState('best_knn_cv'));
  const [stateB, setStateB] = useState<ModelSlotState>(() => makeDefaultState('best_mlp_3hidden'));
  const [evalA, setEvalA] = useState<RunResult | null>(null);
  const [evalB, setEvalB] = useState<RunResult | null>(null);
  const [sigA, setSigA] = useState('');
  const [sigB, setSigB] = useState('');

  useEffect(() => {
    Promise.all([
      fetch('./data/titanic_dataset.json').then((r) => r.json()),
      fetch('./data/saved_models.json').then((r) => r.json()),
      fetch('./data/experiments.json').then((r) => r.json()),
      fetch('./data/full_grid.json').then((r) => r.json()),
    ])
      .then(([td, sm, ex, fg]) => {
        setDataset(td); setSavedBundle(sm); setExperiments(ex); setFullGrid(fg);
      })
      .catch((err) => setError(String(err)));
  }, []);

  const persistImported = (next: Record<string, SavedModelEntry>) => {
    setImportedModels(next);
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(next)); } catch { /* ignore */ }
  };

  const handleSaveImported = (entries: SavedModelEntry[]) => {
    const next = { ...importedModels };
    for (const e of entries) next[e.key] = e;
    persistImported(next);
  };

  const handleDeleteImported = (key: string) => {
    const next = { ...importedModels };
    delete next[key];
    persistImported(next);
    if (stateA.savedPreset === key) setStateA((s) => ({ ...s, savedPreset: null }));
    if (stateB.savedPreset === key) setStateB((s) => ({ ...s, savedPreset: null }));
  };

  const handleLoadImportedToSlot = (slot: 'a' | 'b', key: string) => {
    if (slot === 'a') setStateA((s) => applyPreset(s, key, importedModels));
    else setStateB((s) => applyPreset(s, key, importedModels));
    setTab('compare');
  };

  const curSigA = useMemo(() => stateSig(stateA), [stateA]);
  const curSigB = useMemo(() => stateSig(stateB), [stateB]);

  useEffect(() => {
    if (!dataset || !savedBundle || curSigA === sigA) return;
    const id = window.setTimeout(() => {
      setEvalA(runModel(dataset, savedBundle, importedModels, stateA));
      setSigA(curSigA);
    }, stateA.savedPreset ? 0 : 160);
    return () => window.clearTimeout(id);
  }, [dataset, savedBundle, importedModels, stateA, curSigA, sigA]);

  useEffect(() => {
    if (!dataset || !savedBundle || curSigB === sigB) return;
    const id = window.setTimeout(() => {
      setEvalB(runModel(dataset, savedBundle, importedModels, stateB));
      setSigB(curSigB);
    }, stateB.savedPreset ? 0 : 160);
    return () => window.clearTimeout(id);
  }, [dataset, savedBundle, importedModels, stateB, curSigB, sigB]);

  const forceRun = () => {
    if (!dataset || !savedBundle) return;
    setEvalA(runModel(dataset, savedBundle, importedModels, stateA)); setSigA(curSigA);
    setEvalB(runModel(dataset, savedBundle, importedModels, stateB)); setSigB(curSigB);
  };

  const verdict = useMemo(() => (evalA && evalB ? computeVerdict(evalA, evalB, split, policyId) : null), [evalA, evalB, split, policyId]);

  const disagreements = useMemo(() => {
    if (!dataset || !evalA || !evalB) return [];
    const { valRows, testRows } = getSplits(dataset);
    const rows = split === 'test' ? testRows : valRows;
    const pA = split === 'test' ? evalA.testPreds : evalA.valPreds;
    const pB = split === 'test' ? evalB.testPreds : evalB.valPreds;
    const sA = split === 'test' ? evalA.testScores : evalA.valScores;
    const sB = split === 'test' ? evalB.testScores : evalB.valScores;
    const out = [];
    for (let i = 0; i < rows.length; i++) {
      if (pA[i] !== pB[i]) out.push({ row: rows[i], predA: pA[i], predB: pB[i], scoreA: sA[i], scoreB: sB[i] });
    }
    return out;
  }, [dataset, evalA, evalB, split]);

  const loadComboToSlot = (slot: 'a' | 'b', patch: Partial<ModelSlotState>) => {
    if (slot === 'a') setStateA((s) => ({ ...s, ...patch, knn: patch.knn || s.knn, neural: patch.neural || s.neural }));
    else setStateB((s) => ({ ...s, ...patch, knn: patch.knn || s.knn, neural: patch.neural || s.neural }));
    setTab('compare');
  };

  const loadWinnerPair = (a: Partial<ModelSlotState>, b: Partial<ModelSlotState>) => {
    setStateA((s) => ({ ...s, ...a, knn: a.knn || s.knn, neural: a.neural || s.neural }));
    setStateB((s) => ({ ...s, ...b, knn: b.knn || s.knn, neural: b.neural || s.neural }));
    setTab('compare');
  };

  if (error) {
    return (
      <div className="loading-screen">
        <AlertTriangle size={28} color="#f87171" />
        <div>Failed to load project data: {error}</div>
      </div>
    );
  }
  if (!dataset || !savedBundle || !experiments || !fullGrid || !evalA || !evalB || !verdict) {
    return (
      <div className="loading-screen">
        <Cpu size={28} color="#3b9eff" />
        <div>Loading Titanic dataset, pre-trained checkpoints &amp; 6,048 combinations…</div>
      </div>
    );
  }

  const mA = split === 'test' ? evalA.testMetrics : evalA.valMetrics;
  const mB = split === 'test' ? evalB.testMetrics : evalB.valMetrics;
  const barData = [
    { metric: 'Accuracy', ModelA: Number((mA.accuracy * 100).toFixed(2)), ModelB: Number((mB.accuracy * 100).toFixed(2)) },
    { metric: 'F1 (C1)', ModelA: Number((mA.f1_c1 * 100).toFixed(2)), ModelB: Number((mB.f1_c1 * 100).toFixed(2)) },
    { metric: 'Macro-F1', ModelA: Number((mA.macro_f1 * 100).toFixed(2)), ModelB: Number((mB.macro_f1 * 100).toFixed(2)) },
    { metric: 'ROC-AUC', ModelA: mA.roc_auc != null ? Number((mA.roc_auc * 100).toFixed(2)) : 0, ModelB: mB.roc_auc != null ? Number((mB.roc_auc * 100).toFixed(2)) : 0 },
    { metric: 'Precision', ModelA: Number((mA.precision_c1 * 100).toFixed(2)), ModelB: Number((mB.precision_c1 * 100).toFixed(2)) },
    { metric: 'Recall', ModelA: Number((mA.recall_c1 * 100).toFixed(2)), ModelB: Number((mB.recall_c1 * 100).toFixed(2)) },
  ];
  const rocData = mergeRocData(evalA, evalB, split);
  const lossData = mergeLossCurves(evalA.lossHistory, evalB.lossHistory);
  const kModel = evalA.kCurve ? evalA : evalB.kCurve ? evalB : null;
  const importedCount = Object.keys(importedModels).length;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon"><Ship size={20} /></div>
          <div>
            <h1>Titanic ML Studio</h1>
            <p>
              Import pre-trained models · Explore all <strong>{fullGrid.meta.total_combinations.toLocaleString()}</strong> combinations · Compare &amp; pick the best
            </p>
          </div>
        </div>

        <div className="topbar-right">
          <button type="button" className="btn btn-sm" onClick={() => { setImportTargetSlot(null); setImportOpen(true); }}>
            <Upload size={13} color="var(--model-a)" />
            Import / Export Models
            {importedCount > 0 && <span className="pill good" style={{ padding: '1px 6px', fontSize: 10.5 }}>{importedCount}</span>}
          </button>

          <nav className="tabs">
            <button type="button" className={`tab-btn ${tab === 'compare' ? 'active' : ''}`} onClick={() => setTab('compare')}>
              <GitCompare size={14} /> Compare &amp; Verdict
            </button>
            <button type="button" className={`tab-btn ${tab === 'combos' ? 'active' : ''}`} onClick={() => setTab('combos')}>
              <Layers size={14} /> All Combinations ({fullGrid.meta.total_combinations.toLocaleString()})
            </button>
            <button type="button" className={`tab-btn ${tab === 'predict' ? 'active' : ''}`} onClick={() => setTab('predict')}>
              <UserCheck size={14} /> Predictor
            </button>
            <button type="button" className={`tab-btn ${tab === 'explore' ? 'active' : ''}`} onClick={() => setTab('explore')}>
              <Database size={14} /> Original Logs
            </button>
          </nav>
        </div>
      </header>

      {tab === 'compare' && (
        <div className="stack-16">
          <div className="toolbar">
            <div className="toolbar-group">
              <span style={{ fontSize: 12, color: 'var(--text-dim)', fontWeight: 500 }}>Quick pairs:</span>
              <button type="button" className="btn btn-sm" onClick={() => { setStateA((s) => applyPreset(s, 'best_knn_cv', importedModels)); setStateB((s) => applyPreset(s, 'best_mlp_3hidden', importedModels)); }}>KNN vs MLP-3</button>
              <button type="button" className="btn btn-sm" onClick={() => { setStateA((s) => applyPreset(s, 'best_knn_cv', importedModels)); setStateB((s) => applyPreset(s, 'best_knn_val', importedModels)); }}>KNN CV vs Val</button>
              <button type="button" className="btn btn-sm" onClick={() => { setStateA((s) => applyPreset(s, 'best_knn_cv', importedModels)); setStateB((s) => applyPreset(s, 'best_feedforward', importedModels)); }}>KNN vs 0-Hid FF</button>
              <button type="button" className="btn btn-sm" onClick={() => { setStateA((s) => applyPreset(s, 'best_mlp_3hidden', importedModels)); setStateB((s) => applyPreset(s, 'baseline_sigmoid_ff', importedModels)); }}>MLP-3 vs Baseline</button>
            </div>
            <div className="toolbar-group">
              <div className="segmented">
                <button type="button" className={`seg-btn ${split === 'test' ? 'active' : ''}`} onClick={() => setSplit('test')}>Test Set (n=105)</button>
                <button type="button" className={`seg-btn ${split === 'val' ? 'active' : ''}`} onClick={() => setSplit('val')}>Validation (n=105)</button>
              </div>
              <button type="button" className="btn btn-primary btn-sm" onClick={forceRun}><Play size={12} /> Run Comparison</button>
            </div>
          </div>

          <div className="grid-2">
            <ModelConfigCard
              slotLabel="Model A" slotKey="a" accent="a" state={stateA} onChange={setStateA}
              copyFromLabel="B"
              onCopyPreproc={() => {
                const p = stateB.family === 'knn' ? stateB.knn.preproc : stateB.neural.preproc;
                setStateA((s) => s.family === 'knn' ? { ...s, savedPreset: null, knn: { ...s.knn, preproc: { ...p } } } : { ...s, savedPreset: null, neural: { ...s.neural, preproc: { ...p } } });
              }}
              onOpenImport={(slot) => { setImportTargetSlot(slot); setImportOpen(true); }}
              importedModels={importedModels} evaluated={evalA} isDirty={curSigA !== sigA}
            />
            <ModelConfigCard
              slotLabel="Model B" slotKey="b" accent="b" state={stateB} onChange={setStateB}
              copyFromLabel="A"
              onCopyPreproc={() => {
                const p = stateA.family === 'knn' ? stateA.knn.preproc : stateA.neural.preproc;
                setStateB((s) => s.family === 'knn' ? { ...s, savedPreset: null, knn: { ...s.knn, preproc: { ...p } } } : { ...s, savedPreset: null, neural: { ...s.neural, preproc: { ...p } } });
              }}
              onOpenImport={(slot) => { setImportTargetSlot(slot); setImportOpen(true); }}
              importedModels={importedModels} evaluated={evalB} isDirty={curSigB !== sigB}
            />
          </div>

          {(evalA.diverged || evalB.diverged) && (
            <div className="note-box warn">
              <AlertTriangle size={16} />
              <span>
                {evalA.diverged && <><strong>Model A diverged:</strong> {evalA.divergeReason}. </>}
                {evalB.diverged && <><strong>Model B diverged:</strong> {evalB.divergeReason}. </>}
                Lower the learning rate or change activation/scaling.
              </span>
            </div>
          )}

          <VerdictPanel verdict={verdict} modelA={evalA} modelB={evalB} split={split} policyId={policyId} onPolicyChange={setPolicyId} />

          <div className="grid-2">
            <div className="card">
              <div className="card-head">
                <div>
                  <h3 className="card-title">Side-by-Side Metrics ({split === 'test' ? 'Test' : 'Validation'})</h3>
                  <p className="card-sub">A: {evalA.label} vs B: {evalB.label}</p>
                </div>
              </div>
              <div style={{ width: '100%', height: 260 }}>
                <ResponsiveContainer>
                  <BarChart data={barData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#22252d" />
                    <XAxis dataKey="metric" stroke="#888" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} stroke="#888" tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={{ background: '#0c0d10', border: '1px solid #343844', borderRadius: 8, fontSize: 12 }} formatter={(v: number) => `${v.toFixed(1)}%`} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="ModelA" name={`A: ${evalA.label}`} fill="#3b9eff" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="ModelB" name={`B: ${evalB.label}`} fill="#a78bfa" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <div className="card-head">
                <div>
                  <h3 className="card-title">ROC Curve Comparison ({split === 'test' ? 'Test' : 'Validation'})</h3>
                  <p className="card-sub">
                    AUC — A: <span className="mono" style={{ color: 'var(--model-a)' }}>{mA.roc_auc != null ? mA.roc_auc.toFixed(4) : '—'}</span> · B: <span className="mono" style={{ color: 'var(--model-b)' }}>{mB.roc_auc != null ? mB.roc_auc.toFixed(4) : '—'}</span>
                  </p>
                </div>
              </div>
              <div style={{ width: '100%', height: 260 }}>
                <ResponsiveContainer>
                  <LineChart data={rocData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#22252d" />
                    <XAxis dataKey="fpr" stroke="#888" tick={{ fontSize: 10 }} />
                    <YAxis domain={[0, 100]} stroke="#888" tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={{ background: '#0c0d10', border: '1px solid #343844', borderRadius: 8, fontSize: 12 }} formatter={(v: number) => `${v}%`} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Line type="linear" dataKey="random" name="Random (0.50)" stroke="#444" strokeDasharray="4 4" dot={false} />
                    {evalA.supportsScore && <Line type="stepAfter" dataKey="modelA" name="Model A TPR" stroke="#3b9eff" strokeWidth={2.2} dot={false} />}
                    {evalB.supportsScore && <Line type="stepAfter" dataKey="modelB" name="Model B TPR" stroke="#a78bfa" strokeWidth={2.2} dot={false} />}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-head">
              <div>
                <h3 className="card-title">Confusion Matrices ({split === 'test' ? 'Test' : 'Validation'})</h3>
                <p className="card-sub">Actual rows vs predicted columns (0 = Not Survived, 1 = Survived)</p>
              </div>
            </div>
            <div className="grid-2" style={{ alignItems: 'center' }}>
              <ConfusionMatrix title="Model A" accent="a" metrics={mA} />
              <ConfusionMatrix title="Model B" accent="b" metrics={mB} />
            </div>
          </div>

          {(kModel || lossData.length > 0) && (
            <div className="grid-2">
              {kModel && kModel.kCurve && (
                <div className="card" style={lossData.length === 0 ? { gridColumn: '1 / -1' } : undefined}>
                  <div className="card-head">
                    <div>
                      <h3 className="card-title">KNN K-Sweep ({kModel === evalA ? 'Model A' : 'Model B'} · {kModel.preprocId})</h3>
                      <p className="card-sub">Odd K = 1..25 across validation set (and 5-fold CV when enabled)</p>
                    </div>
                  </div>
                  <div style={{ width: '100%', height: 220 }}>
                    <ResponsiveContainer>
                      <LineChart data={kModel.kCurve.map((c) => ({ k: c.k, Accuracy: Number((c.valAcc * 100).toFixed(2)), F1: Number((c.valF1 * 100).toFixed(2)), ...(c.cvF1 !== undefined ? { CV_F1: Number((c.cvF1 * 100).toFixed(2)) } : {}) }))}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#22252d" />
                        <XAxis dataKey="k" stroke="#888" tick={{ fontSize: 11 }} />
                        <YAxis domain={[50, 100]} stroke="#888" tick={{ fontSize: 11 }} unit="%" />
                        <Tooltip contentStyle={{ background: '#0c0d10', border: '1px solid #343844', borderRadius: 8, fontSize: 12 }} formatter={(v: number) => `${v.toFixed(1)}%`} />
                        <Legend wrapperStyle={{ fontSize: 12 }} />
                        <Line type="monotone" dataKey="Accuracy" stroke="#3b9eff" strokeWidth={2} dot={{ r: 3 }} />
                        <Line type="monotone" dataKey="F1" stroke="#34d399" strokeWidth={2} dot={{ r: 3 }} />
                        {kModel.kCurve.some((c) => c.cvF1 !== undefined) && <Line type="monotone" dataKey="CV_F1" name="5-Fold CV F1" stroke="#f5a623" strokeWidth={2} dot={{ r: 3 }} />}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {lossData.length > 0 && (
                <div className="card" style={!kModel ? { gridColumn: '1 / -1' } : undefined}>
                  <div className="card-head">
                    <div>
                      <h3 className="card-title">Training Loss Curve</h3>
                      <p className="card-sub">
                        {evalA.lossHistory?.length ? <span style={{ color: 'var(--model-a)', marginRight: 10 }}>A final: <span className="mono">{evalA.lossHistory[evalA.lossHistory.length - 1].toFixed(4)}</span></span> : null}
                        {evalB.lossHistory?.length ? <span style={{ color: 'var(--model-b)' }}>B final: <span className="mono">{evalB.lossHistory[evalB.lossHistory.length - 1].toFixed(4)}</span></span> : null}
                      </p>
                    </div>
                  </div>
                  <div style={{ width: '100%', height: 220 }}>
                    <ResponsiveContainer>
                      <LineChart data={lossData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#22252d" />
                        <XAxis dataKey="epoch" stroke="#888" tick={{ fontSize: 11 }} />
                        <YAxis stroke="#888" tick={{ fontSize: 11 }} />
                        <Tooltip contentStyle={{ background: '#0c0d10', border: '1px solid #343844', borderRadius: 8, fontSize: 12 }} />
                        <Legend wrapperStyle={{ fontSize: 12 }} />
                        {evalA.lossHistory?.length ? <Line type="monotone" dataKey="lossA" name={`A: ${evalA.lossLabel}`} stroke="#3b9eff" strokeWidth={2} dot={false} /> : null}
                        {evalB.lossHistory?.length ? <Line type="monotone" dataKey="lossB" name={`B: ${evalB.lossLabel}`} stroke="#a78bfa" strokeWidth={2} dot={false} /> : null}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="card">
            <div className="card-head" style={{ flexWrap: 'wrap' }}>
              <div>
                <h3 className="card-title">Prediction Disagreements ({disagreements.length} of {mA.n_samples} passengers)</h3>
                <p className="card-sub">Passengers on the {split === 'test' ? 'test' : 'validation'} split where Model A and Model B disagree.</p>
              </div>
              <div style={{ display: 'flex', gap: 8 }}>
                <span className="pill a mono">A right: {disagreements.filter((d) => d.predA === d.row.Survived).length}</span>
                <span className="pill b mono">B right: {disagreements.filter((d) => d.predB === d.row.Survived).length}</span>
              </div>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>ID</th><th>Passenger</th><th>Class</th><th>Sex</th><th>Age</th><th>Fare</th><th>Actual</th><th>Model A</th><th>Model B</th><th>Winner</th></tr>
                </thead>
                <tbody>
                  {disagreements.map((d) => {
                    const aRight = d.predA === d.row.Survived;
                    return (
                      <tr key={d.row.PassengerId}>
                        <td className="mono">{d.row.PassengerId}</td>
                        <td style={{ maxWidth: 230, overflow: 'hidden', textOverflow: 'ellipsis' }}>{d.row.Name}</td>
                        <td className="mono">{d.row.Pclass}</td>
                        <td>{d.row.Sex}</td>
                        <td className="mono">{d.row.Age ?? '—'}</td>
                        <td className="mono">{d.row.Fare != null ? `$${d.row.Fare.toFixed(1)}` : '—'}</td>
                        <td><span className={`pill ${d.row.Survived === 1 ? 'good' : 'bad'}`}>{d.row.Survived}</span></td>
                        <td className="mono">{d.predA} {d.scoreA != null ? `(${d.scoreA.toFixed(2)})` : ''}</td>
                        <td className="mono">{d.predB} {d.scoreB != null ? `(${d.scoreB.toFixed(2)})` : ''}</td>
                        <td><span className={`pill ${aRight ? 'a' : 'b'}`}>{aRight ? 'A ✓' : 'B ✓'}</span></td>
                      </tr>
                    );
                  })}
                  {disagreements.length === 0 && (
                    <tr><td colSpan={10} style={{ textAlign: 'center', color: 'var(--text-dim)', padding: 18 }}>Both models agree on every passenger in this split.</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {tab === 'combos' && (
        <AllCombinationsTab fullGrid={fullGrid} dataset={dataset} onLoadCombo={loadComboToSlot} onLoadWinnerPair={loadWinnerPair} />
      )}
      {tab === 'predict' && <PredictorTab dataset={dataset} modelA={evalA} modelB={evalB} />}
      {tab === 'explore' && <ExplorerTab experiments={experiments} />}

      <ImportModal
        open={importOpen} onClose={() => setImportOpen(false)} dataset={dataset}
        targetSlot={importTargetSlot} importedModels={importedModels}
        onSaveImported={handleSaveImported} onDeleteImported={handleDeleteImported}
        onLoadToSlot={handleLoadImportedToSlot} modelA={evalA} modelB={evalB}
      />

      <footer className="footer">
        <span>Titanic ML Studio v2 · Import/export pre-trained checkpoints · 6,048 combinations · Automated verdict</span>
        <a href="https://github.com/tad12e/ML_project" target="_blank" rel="noreferrer">Source: github.com/tad12e/ML_project</a>
      </footer>
    </div>
  );
}
