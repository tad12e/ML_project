import React, { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  AlertTriangle,
  Cpu,
  Database,
  Layers,
  Play,
  Sliders,
  Sparkles,
  Table2,
  UserCheck,
} from 'lucide-react';
import {
  DatasetPayload,
  ExperimentsPayload,
  RunResult,
  SavedModelsPayload,
} from './ml/types';
import { evaluateSavedModel, getSplits, runLiveKnn, runLiveNeural } from './ml/engine';
import {
  ModelConfigCard,
  SAVED_PRESET_DEFS,
  SlotState,
  applyPresetToSlot,
} from './components/ModelConfigCard';
import { ConfusionMatrix } from './components/ConfusionMatrix';
import { ExplorerTab } from './components/ExplorerTab';
import { PredictorTab } from './components/PredictorTab';
import { SweepTab } from './components/SweepTab';

type Tab = 'compare' | 'sweep' | 'predict' | 'explore';
type EvalSplit = 'test' | 'val';

function fmtPct(v: number | null | undefined) {
  if (v === null || v === undefined) return '—';
  return `${(v * 100).toFixed(1)}%`;
}

function fmtDelta(a: number | null | undefined, b: number | null | undefined) {
  if (a === null || a === undefined || b === null || b === undefined) return '—';
  const diff = (a - b) * 100;
  if (Math.abs(diff) < 0.05) return 'Tie (0.0 pp)';
  return diff > 0 ? `A leads +${diff.toFixed(1)} pp` : `B leads +${Math.abs(diff).toFixed(1)} pp`;
}

function buildLossSeries(
  histA: number[] | undefined,
  histB: number[] | undefined,
  maxPts = 140
) {
  const len = Math.max(histA?.length || 0, histB?.length || 0);
  if (len === 0) return [];
  const step = Math.max(1, Math.floor(len / maxPts));
  const out: Array<{ epoch: number; lossA?: number; lossB?: number }> = [];
  for (let i = 0; i < len; i += step) {
    out.push({
      epoch: i + 1,
      lossA: histA && i < histA.length ? Number(histA[i].toFixed(5)) : undefined,
      lossB: histB && i < histB.length ? Number(histB[i].toFixed(5)) : undefined,
    });
  }
  const last = len - 1;
  if (out[out.length - 1]?.epoch !== len) {
    out.push({
      epoch: len,
      lossA: histA && last < histA.length ? Number(histA[last].toFixed(5)) : undefined,
      lossB: histB && last < histB.length ? Number(histB[last].toFixed(5)) : undefined,
    });
  }
  return out;
}

function createDefaultSlot(presetKey: string): SlotState {
  const base: SlotState = {
    family: 'knn',
    savedPreset: null,
    knn: { k: 11, metric: 'manhattan', preproc: { missing: 'M3', encoding: 'E3', scaling: 'S2' } },
    neural: {
      variant: 'mlp3',
      hiddenNeurons: 3,
      mlpActivation: 'relu',
      singleActivation: 'Leaky ReLU',
      lr: 0.5,
      epochs: 300,
      threshold: 0.5,
      seed: 42,
      preproc: { missing: 'M1', encoding: 'E3', scaling: 'S3' },
    },
  };
  return applyPresetToSlot(base, presetKey);
}

function runSlot(
  dataset: DatasetPayload,
  savedModels: SavedModelsPayload,
  slot: SlotState
): RunResult {
  if (slot.savedPreset && savedModels.models[slot.savedPreset]) {
    return evaluateSavedModel(dataset, savedModels.models[slot.savedPreset]);
  }
  if (slot.family === 'knn') {
    return runLiveKnn(dataset, slot.knn);
  }
  return runLiveNeural(dataset, slot.neural);
}

function slotKey(slot: SlotState): string {
  if (slot.savedPreset) return `saved:${slot.savedPreset}`;
  if (slot.family === 'knn') return `live:knn:${JSON.stringify(slot.knn)}`;
  return `live:nn:${JSON.stringify(slot.neural)}`;
}

export const App: React.FC = () => {
  const [dataset, setDataset] = useState<DatasetPayload | null>(null);
  const [savedModels, setSavedModels] = useState<SavedModelsPayload | null>(null);
  const [experiments, setExperiments] = useState<ExperimentsPayload | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [tab, setTab] = useState<Tab>('compare');
  const [evalSplit, setEvalSplit] = useState<EvalSplit>('test');

  // Independent A & B slots (each can be KNN or Neural Network, saved or live!)
  const [slotA, setSlotA] = useState<SlotState>(() => createDefaultSlot('best_knn_cv'));
  const [slotB, setSlotB] = useState<SlotState>(() => createDefaultSlot('best_mlp_3hidden'));

  const [modelA, setModelA] = useState<RunResult | null>(null);
  const [modelB, setModelB] = useState<RunResult | null>(null);
  const [ranKeyA, setRanKeyA] = useState<string>('');
  const [ranKeyB, setRanKeyB] = useState<string>('');

  useEffect(() => {
    Promise.all([
      fetch('./data/titanic_dataset.json').then((r) => r.json()),
      fetch('./data/saved_models.json').then((r) => r.json()),
      fetch('./data/experiments.json').then((r) => r.json()),
    ])
      .then(([ds, sm, ex]) => {
        setDataset(ds);
        setSavedModels(sm);
        setExperiments(ex);
      })
      .catch((err) => setLoadError(String(err)));
  }, []);

  const keyA = useMemo(() => slotKey(slotA), [slotA]);
  const keyB = useMemo(() => slotKey(slotB), [slotB]);

  // Auto-run Model A when its settings change (debounced lightly for smooth sliders)
  useEffect(() => {
    if (!dataset || !savedModels || keyA === ranKeyA) return;
    const delay = slotA.savedPreset ? 0 : 180;
    const timer = window.setTimeout(() => {
      setModelA(runSlot(dataset, savedModels, slotA));
      setRanKeyA(keyA);
    }, delay);
    return () => window.clearTimeout(timer);
  }, [dataset, savedModels, slotA, keyA, ranKeyA]);

  // Auto-run Model B when its settings change
  useEffect(() => {
    if (!dataset || !savedModels || keyB === ranKeyB) return;
    const delay = slotB.savedPreset ? 0 : 180;
    const timer = window.setTimeout(() => {
      setModelB(runSlot(dataset, savedModels, slotB));
      setRanKeyB(keyB);
    }, delay);
    return () => window.clearTimeout(timer);
  }, [dataset, savedModels, slotB, keyB, ranKeyB]);

  const handleRunNow = () => {
    if (!dataset || !savedModels) return;
    setModelA(runSlot(dataset, savedModels, slotA));
    setRanKeyA(keyA);
    setModelB(runSlot(dataset, savedModels, slotB));
    setRanKeyB(keyB);
  };

  const applyQuickPair = (presetA: string, presetB: string) => {
    setSlotA((prev) => applyPresetToSlot(prev, presetA));
    setSlotB((prev) => applyPresetToSlot(prev, presetB));
  };

  const disagreements = useMemo(() => {
    if (!dataset || !modelA || !modelB) return [];
    const { valRows, testRows } = getSplits(dataset);
    const rows = evalSplit === 'test' ? testRows : valRows;
    const predsA = evalSplit === 'test' ? modelA.testPreds : modelA.valPreds;
    const predsB = evalSplit === 'test' ? modelB.testPreds : modelB.valPreds;
    const scoresA = evalSplit === 'test' ? modelA.testScores : modelA.valScores;
    const scoresB = evalSplit === 'test' ? modelB.testScores : modelB.valScores;
    const items = [];
    for (let i = 0; i < rows.length; i++) {
      if (predsA[i] !== predsB[i]) {
        items.push({
          row: rows[i],
          predA: predsA[i],
          predB: predsB[i],
          scoreA: scoresA[i],
          scoreB: scoresB[i],
        });
      }
    }
    return items;
  }, [dataset, modelA, modelB, evalSplit]);

  if (loadError) {
    return (
      <div className="loading-screen">
        <AlertTriangle size={28} color="#f87171" />
        <div>Failed to load project data: {loadError}</div>
      </div>
    );
  }

  if (!dataset || !savedModels || !experiments || !modelA || !modelB) {
    return (
      <div className="loading-screen">
        <Cpu size={28} color="#3291ff" />
        <div>Loading Titanic dataset &amp; exported model checkpoints…</div>
      </div>
    );
  }

  const mA = evalSplit === 'test' ? modelA.testMetrics : modelA.valMetrics;
  const mB = evalSplit === 'test' ? modelB.testMetrics : modelB.valMetrics;

  const kpis = [
    { label: 'Accuracy', a: mA.accuracy, b: mB.accuracy },
    { label: 'Survivor F1 (C1)', a: mA.f1_c1, b: mB.f1_c1 },
    { label: 'Macro-F1', a: mA.macro_f1, b: mB.macro_f1 },
    { label: 'ROC-AUC', a: mA.roc_auc, b: mB.roc_auc },
    { label: 'Precision (C1)', a: mA.precision_c1, b: mB.precision_c1 },
    { label: 'Recall (C1)', a: mA.recall_c1, b: mB.recall_c1 },
  ];

  const barData = kpis.map((k) => ({
    metric: k.label.replace(' (C1)', ''),
    ModelA: k.a !== null ? Number((k.a * 100).toFixed(2)) : 0,
    ModelB: k.b !== null ? Number((k.b * 100).toFixed(2)) : 0,
  }));

  const lossData = buildLossSeries(modelA.lossHistory, modelB.lossHistory);
  const kCurveModel = modelA.kCurve ? modelA : modelB.kCurve ? modelB : null;
  const anyLive = !slotA.savedPreset || !slotB.savedPreset;

  const lastLoss = (arr?: number[]) =>
    arr && arr.length > 0 ? arr[arr.length - 1].toFixed(4) : null;

  return (
    <div className="app-shell">
      {/* Header */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Sparkles size={19} />
          </div>
          <div>
            <h1>Titanic ML Studio</h1>
            <p>
              Compare KNN vs. KNN, KNN vs. Feedforward/MLP, or MLP vs. Single-Layer FF ·{' '}
              <span className="mono">n={dataset.meta.counts.total_raw}</span> · split 70/15/15
            </p>
          </div>
        </div>
        <nav className="tabs">
          <button
            type="button"
            className={`tab-btn ${tab === 'compare' ? 'active' : ''}`}
            onClick={() => setTab('compare')}
          >
            <Sliders size={14} /> Compare &amp; Configure
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'sweep' ? 'active' : ''}`}
            onClick={() => setTab('sweep')}
          >
            <Layers size={14} /> Preprocessing Sweep
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'predict' ? 'active' : ''}`}
            onClick={() => setTab('predict')}
          >
            <UserCheck size={14} /> Passenger Predictor
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'explore' ? 'active' : ''}`}
            onClick={() => setTab('explore')}
          >
            <Table2 size={14} /> Experiment Explorer
          </button>
        </nav>
      </header>

      {tab === 'compare' && (
        <div className="stack-16">
          {/* Toolbar: quick comparison pairs + split + manual re-run */}
          <div className="toolbar">
            <div className="toolbar-group">
              <span style={{ fontSize: 12, color: 'var(--text-dim)', fontWeight: 500 }}>Quick pairs:</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => applyQuickPair('best_knn_cv', 'best_mlp_3hidden')}
              >
                KNN vs MLP-3
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => applyQuickPair('best_knn_cv', 'best_knn_val')}
              >
                KNN vs KNN (CV vs Val)
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => applyQuickPair('best_knn_cv', 'best_feedforward')}
              >
                KNN vs 0-Hid FF
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => applyQuickPair('best_mlp_3hidden', 'best_feedforward')}
              >
                MLP-3 vs 0-Hid FF
              </button>
            </div>

            <div className="toolbar-group">
              <div className="segmented">
                <button
                  type="button"
                  className={`seg-btn ${evalSplit === 'test' ? 'active' : ''}`}
                  onClick={() => setEvalSplit('test')}
                >
                  Test Set (n=105)
                </button>
                <button
                  type="button"
                  className={`seg-btn ${evalSplit === 'val' ? 'active' : ''}`}
                  onClick={() => setEvalSplit('val')}
                >
                  Validation (n=105)
                </button>
              </div>
              <button type="button" className="btn btn-primary" onClick={handleRunNow}>
                <Play size={13} /> Run Comparison
              </button>
              <span className="pill">
                <Database size={11} /> Browser-only · Zero server
              </span>
            </div>
          </div>

          {anyLive && (
            <div className="note-box">
              Every dropdown below retrains live in your browser (~150–300 ms). Saved presets load exact Colab Python
              weights until you tweak a setting. Note: live Neural Network training uses a deterministic JS RNG
              (Mulberry32) instead of NumPy&apos;s PCG64, so custom neural metrics can vary slightly from Python.
            </div>
          )}

          {/* Side-by-side Full Config Cards (ALWAYS visible) */}
          <div className="grid-2">
            <ModelConfigCard
              slotLabel="Model A"
              accent="a"
              state={slotA}
              onChange={setSlotA}
              copyFromLabel="B"
              onCopyPreproc={() => {
                const preprocB = slotB.family === 'knn' ? slotB.knn.preproc : slotB.neural.preproc;
                setSlotA((prev) =>
                  prev.family === 'knn'
                    ? { ...prev, savedPreset: null, knn: { ...prev.knn, preproc: { ...preprocB } } }
                    : { ...prev, savedPreset: null, neural: { ...prev.neural, preproc: { ...preprocB } } }
                );
              }}
              runtimeMs={modelA.trainTimeMs}
              isDirty={keyA !== ranKeyA}
              isSavedActive={Boolean(slotA.savedPreset && SAVED_PRESET_DEFS[slotA.savedPreset])}
              activeSubtitle={modelA.subtitle}
              resolvedK={modelA.selectedK}
            />
            <ModelConfigCard
              slotLabel="Model B"
              accent="b"
              state={slotB}
              onChange={setSlotB}
              copyFromLabel="A"
              onCopyPreproc={() => {
                const preprocA = slotA.family === 'knn' ? slotA.knn.preproc : slotA.neural.preproc;
                setSlotB((prev) =>
                  prev.family === 'knn'
                    ? { ...prev, savedPreset: null, knn: { ...prev.knn, preproc: { ...preprocA } } }
                    : { ...prev, savedPreset: null, neural: { ...prev.neural, preproc: { ...preprocA } } }
                );
              }}
              runtimeMs={modelB.trainTimeMs}
              isDirty={keyB !== ranKeyB}
              isSavedActive={Boolean(slotB.savedPreset && SAVED_PRESET_DEFS[slotB.savedPreset])}
              activeSubtitle={modelB.subtitle}
              resolvedK={modelB.selectedK}
            />
          </div>

          {(modelA.diverged || modelB.diverged) && (
            <div className="note-box warn">
              <AlertTriangle size={16} />
              <span>
                {modelA.diverged && (
                  <>
                    <strong>Model A diverged:</strong> {modelA.divergeReason}.{' '}
                  </>
                )}
                {modelB.diverged && (
                  <>
                    <strong>Model B diverged:</strong> {modelB.divergeReason}.{' '}
                  </>
                )}
                Try lowering the learning rate or switching activation/scaling.
              </span>
            </div>
          )}

          {/* KPI Comparison Cards */}
          <div className="grid-6">
            {kpis.map((k) => {
              const aWins = k.a !== null && k.b !== null && k.a > k.b + 1e-9;
              const bWins = k.a !== null && k.b !== null && k.b > k.a + 1e-9;
              return (
                <div key={k.label} className="kpi">
                  <div className="kpi-label">{k.label}</div>
                  <div className="kpi-row">
                    <span className="kpi-name a">A</span>
                    <span className={`kpi-val ${bWins ? 'dim' : ''}`}>{fmtPct(k.a)}</span>
                  </div>
                  <div className="kpi-row">
                    <span className="kpi-name b">B</span>
                    <span className={`kpi-val ${aWins ? 'dim' : ''}`}>{fmtPct(k.b)}</span>
                  </div>
                  <div className="kpi-delta">{fmtDelta(k.a, k.b)}</div>
                </div>
              );
            })}
          </div>

          {/* Charts Row */}
          <div className="grid-2">
            <div className="card">
              <div className="card-head">
                <div>
                  <h3 className="card-title">Side-by-Side Metrics ({evalSplit === 'test' ? 'Test' : 'Validation'})</h3>
                  <p className="card-sub">
                    <span style={{ color: 'var(--model-a)' }}>A: {modelA.label}</span> vs{' '}
                    <span style={{ color: 'var(--model-b)' }}>B: {modelB.label}</span>
                  </p>
                </div>
              </div>
              <div style={{ width: '100%', height: 270 }}>
                <ResponsiveContainer>
                  <BarChart data={barData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#222222" />
                    <XAxis dataKey="metric" stroke="#888888" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} stroke="#888888" tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip
                      contentStyle={{
                        background: '#0a0a0a',
                        border: '1px solid #333333',
                        borderRadius: 8,
                        fontSize: 12,
                      }}
                      formatter={(v: number) => `${v.toFixed(1)}%`}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="ModelA" name={`A: ${modelA.label}`} fill="#3291ff" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="ModelB" name={`B: ${modelB.label}`} fill="#a78bfa" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <div className="card-head">
                <div>
                  <h3 className="card-title">Confusion Matrices ({evalSplit === 'test' ? 'Test' : 'Validation'})</h3>
                  <p className="card-sub">Actual rows vs. predicted columns (0 = Not Survived, 1 = Survived)</p>
                </div>
              </div>
              <div className="grid-2" style={{ alignItems: 'center', marginTop: 12 }}>
                <ConfusionMatrix title="Model A" accent="a" metrics={mA} />
                <ConfusionMatrix title="Model B" accent="b" metrics={mB} />
              </div>
            </div>
          </div>

          {/* Diagnostic Curves */}
          {(kCurveModel || lossData.length > 0) && (
            <div className="grid-2">
              {kCurveModel && kCurveModel.kCurve && (
                <div className="card" style={lossData.length === 0 ? { gridColumn: '1 / -1' } : undefined}>
                  <div className="card-head">
                    <div>
                      <h3 className="card-title">
                        KNN K-Sweep ({kCurveModel === modelA ? 'Model A' : 'Model B'} · {kCurveModel.preprocId})
                      </h3>
                      <p className="card-sub">
                        {kCurveModel.kCurve.some((p) => p.cvF1 !== undefined)
                          ? 'Validation Accuracy/F1 vs. Stratified 5-Fold CV Mean F1 (K = 1..19)'
                          : 'Live sweep across odd K = 1..25 on the validation set'}
                      </p>
                    </div>
                  </div>
                  <div style={{ width: '100%', height: 220 }}>
                    <ResponsiveContainer>
                      <LineChart
                        data={kCurveModel.kCurve.map((p) => ({
                          k: p.k,
                          F1: Number((p.valF1 * 100).toFixed(2)),
                          Accuracy: Number((p.valAcc * 100).toFixed(2)),
                          ...(p.cvF1 !== undefined ? { CV_F1: Number((p.cvF1 * 100).toFixed(2)) } : {}),
                        }))}
                        margin={{ top: 8, right: 12, left: -12, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#222222" />
                        <XAxis dataKey="k" stroke="#888888" tick={{ fontSize: 11 }} />
                        <YAxis domain={[50, 100]} stroke="#888888" tick={{ fontSize: 11 }} unit="%" />
                        <Tooltip
                          contentStyle={{
                            background: '#0a0a0a',
                            border: '1px solid #333333',
                            borderRadius: 8,
                            fontSize: 12,
                          }}
                          formatter={(v: number) => `${v.toFixed(1)}%`}
                        />
                        <Legend wrapperStyle={{ fontSize: 12 }} />
                        <Line type="monotone" dataKey="Accuracy" name="Val Accuracy" stroke="#3291ff" strokeWidth={2} dot={{ r: 3 }} />
                        <Line type="monotone" dataKey="F1" name="Val F1" stroke="#34d399" strokeWidth={2} dot={{ r: 3 }} />
                        {kCurveModel.kCurve.some((p) => p.cvF1 !== undefined) && (
                          <Line type="monotone" dataKey="CV_F1" name="5-Fold CV F1" stroke="#f5a623" strokeWidth={2} dot={{ r: 3 }} />
                        )}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {lossData.length > 0 && (
                <div className="card" style={!kCurveModel ? { gridColumn: '1 / -1' } : undefined}>
                  <div className="card-head">
                    <div>
                      <h3 className="card-title">Training Loss Curve</h3>
                      <p className="card-sub">
                        {modelA.lossHistory?.length ? (
                          <span style={{ color: 'var(--model-a)', marginRight: 10 }}>
                            A final: <span className="mono">{lastLoss(modelA.lossHistory)}</span>
                          </span>
                        ) : null}
                        {modelB.lossHistory?.length ? (
                          <span style={{ color: 'var(--model-b)' }}>
                            B final: <span className="mono">{lastLoss(modelB.lossHistory)}</span>
                          </span>
                        ) : null}
                      </p>
                    </div>
                  </div>
                  <div style={{ width: '100%', height: 220 }}>
                    <ResponsiveContainer>
                      <LineChart data={lossData} margin={{ top: 8, right: 12, left: -8, bottom: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#222222" />
                        <XAxis dataKey="epoch" stroke="#888888" tick={{ fontSize: 11 }} />
                        <YAxis stroke="#888888" tick={{ fontSize: 11 }} />
                        <Tooltip
                          contentStyle={{
                            background: '#121824',
                            border: '1px solid #32425d',
                            borderRadius: 8,
                            fontSize: 12,
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: 12 }} />
                        {modelA.lossHistory?.length ? (
                          <Line
                            type="monotone"
                            dataKey="lossA"
                            name={`A: ${modelA.lossLabel || 'Loss'}`}
                            stroke="#3291ff"
                            strokeWidth={2}
                            dot={false}
                          />
                        ) : null}
                        {modelB.lossHistory?.length ? (
                          <Line
                            type="monotone"
                            dataKey="lossB"
                            name={`B: ${modelB.lossLabel || 'Loss'}`}
                            stroke="#a78bfa"
                            strokeWidth={2}
                            dot={false}
                          />
                        ) : null}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Disagreement Table */}
          <div className="card">
            <div className="card-head">
              <div>
                <h3 className="card-title">
                  Prediction Disagreements ({disagreements.length} of {mA.n_samples} passengers)
                </h3>
                <p className="card-sub">
                  Passengers on the {evalSplit === 'test' ? 'test' : 'validation'} split where Model A and Model B
                  predict opposite outcomes.
                </p>
              </div>
              <div style={{ display: 'flex', gap: 8 }}>
                <span className="pill a mono">
                  A right: {disagreements.filter((d) => d.predA === d.row.Survived).length}
                </span>
                <span className="pill b mono">
                  B right: {disagreements.filter((d) => d.predB === d.row.Survived).length}
                </span>
              </div>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Passenger</th>
                    <th>Class</th>
                    <th>Sex</th>
                    <th>Age</th>
                    <th>Fare</th>
                    <th>Actual</th>
                    <th>Model A</th>
                    <th>Model B</th>
                    <th>Winner</th>
                  </tr>
                </thead>
                <tbody>
                  {disagreements.map(({ row, predA, predB, scoreA, scoreB }) => {
                    const aOk = predA === row.Survived;
                    return (
                      <tr key={row.PassengerId}>
                        <td className="mono">{row.PassengerId}</td>
                        <td style={{ maxWidth: 230, overflow: 'hidden', textOverflow: 'ellipsis' }}>{row.Name}</td>
                        <td className="mono">{row.Pclass}</td>
                        <td>{row.Sex}</td>
                        <td className="mono">{row.Age ?? '—'}</td>
                        <td className="mono">{row.Fare !== null ? `$${row.Fare.toFixed(1)}` : '—'}</td>
                        <td>
                          <span className={`pill ${row.Survived === 1 ? 'good' : 'bad'}`}>
                            {row.Survived}
                          </span>
                        </td>
                        <td className="mono">
                          {predA} {scoreA !== null ? `(${scoreA.toFixed(2)})` : ''}
                        </td>
                        <td className="mono">
                          {predB} {scoreB !== null ? `(${scoreB.toFixed(2)})` : ''}
                        </td>
                        <td>
                          <span className={`pill ${aOk ? 'a' : 'b'}`}>{aOk ? 'A ✓' : 'B ✓'}</span>
                        </td>
                      </tr>
                    );
                  })}
                  {disagreements.length === 0 && (
                    <tr>
                      <td colSpan={10} style={{ textAlign: 'center', color: 'var(--text-dim)', padding: 18 }}>
                        Both models agree on every passenger in this split.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {tab === 'sweep' && <SweepTab dataset={dataset} />}

      {tab === 'predict' && <PredictorTab dataset={dataset} modelA={modelA} modelB={modelB} />}

      {tab === 'explore' && <ExplorerTab experiments={experiments} />}

      <footer className="footer">
        <span>Titanic ML Studio · Built from scratch (KNN, Single-Layer FF &amp; 3-Hidden-Neuron MLP)</span>
        <a href="https://github.com/tad12e/ML_project" target="_blank" rel="noreferrer">
          Source: github.com/tad12e/ML_project
        </a>
      </footer>
    </div>
  );
};
