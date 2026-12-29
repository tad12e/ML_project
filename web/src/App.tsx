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
  Database,
  Play,
  Sliders,
  Sparkles,
  Table2,
  UserCheck,
  Archive,
  Cpu,
} from 'lucide-react';
import {
  DatasetPayload,
  ExperimentsPayload,
  KnnConfig,
  NeuralConfig,
  RunResult,
  SavedModelsPayload,
} from './ml/types';
import { evaluateSavedModel, getSplits, runLiveKnn, runLiveNeural } from './ml/engine';
import { KnnConfigCard, NeuralConfigCard } from './components/ModelConfigCard';
import { ConfusionMatrix } from './components/ConfusionMatrix';
import { ExplorerTab } from './components/ExplorerTab';
import { PredictorTab } from './components/PredictorTab';

type Tab = 'compare' | 'predict' | 'explore';
type Mode = 'live' | 'saved';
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

function downsampleLoss(history: number[] | undefined, maxPts = 140) {
  if (!history || history.length === 0) return [];
  const step = Math.max(1, Math.floor(history.length / maxPts));
  const out: Array<{ epoch: number; loss: number }> = [];
  for (let i = 0; i < history.length; i += step) {
    out.push({ epoch: i + 1, loss: Number(history[i].toFixed(5)) });
  }
  if (out[out.length - 1].epoch !== history.length) {
    out.push({ epoch: history.length, loss: Number(history[history.length - 1].toFixed(5)) });
  }
  return out;
}

export const App: React.FC = () => {
  const [dataset, setDataset] = useState<DatasetPayload | null>(null);
  const [savedModels, setSavedModels] = useState<SavedModelsPayload | null>(null);
  const [experiments, setExperiments] = useState<ExperimentsPayload | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [tab, setTab] = useState<Tab>('compare');
  const [mode, setMode] = useState<Mode>('saved');
  const [evalSplit, setEvalSplit] = useState<EvalSplit>('test');

  // Saved preset selections
  const [savedAKey, setSavedAKey] = useState<string>('best_knn_cv');
  const [savedBKey, setSavedBKey] = useState<string>('best_mlp_3hidden');

  // Live training configurations
  const [liveKnnCfg, setLiveKnnCfg] = useState<KnnConfig>({
    k: 11,
    metric: 'manhattan',
    preproc: { missing: 'M3', encoding: 'E3', scaling: 'S2' },
  });
  const [liveNeuralCfg, setLiveNeuralCfg] = useState<NeuralConfig>({
    variant: 'mlp3',
    hiddenNeurons: 3,
    mlpActivation: 'relu',
    singleActivation: 'Leaky ReLU',
    lr: 0.5,
    epochs: 300,
    threshold: 0.5,
    seed: 42,
    preproc: { missing: 'M1', encoding: 'E3', scaling: 'S3' },
  });

  const [liveResA, setLiveResA] = useState<RunResult | null>(null);
  const [liveResB, setLiveResB] = useState<RunResult | null>(null);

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

  const savedResA = useMemo(() => {
    if (!dataset || !savedModels) return null;
    return evaluateSavedModel(dataset, savedModels.models[savedAKey]);
  }, [dataset, savedModels, savedAKey]);

  const savedResB = useMemo(() => {
    if (!dataset || !savedModels) return null;
    return evaluateSavedModel(dataset, savedModels.models[savedBKey]);
  }, [dataset, savedModels, savedBKey]);

  // Run live training automatically the first time user switches to Live mode
  useEffect(() => {
    if (mode === 'live' && dataset && (!liveResA || !liveResB)) {
      setLiveResA(runLiveKnn(dataset, liveKnnCfg));
      setLiveResB(runLiveNeural(dataset, liveNeuralCfg));
    }
  }, [mode, dataset]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleTrainLive = () => {
    if (!dataset) return;
    setLiveResA(runLiveKnn(dataset, liveKnnCfg));
    setLiveResB(runLiveNeural(dataset, liveNeuralCfg));
  };

  const modelA = mode === 'saved' ? savedResA : liveResA;
  const modelB = mode === 'saved' ? savedResB : liveResB;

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
        <Cpu size={28} color="#38bdf8" />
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

  const lossData = downsampleLoss(modelB.lossHistory);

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
              Configure &amp; compare from-scratch KNN and Neural Network models ·{' '}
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
          {/* Toolbar */}
          <div className="toolbar">
            <div className="toolbar-group">
              <div className="segmented">
                <button
                  type="button"
                  className={`seg-btn ${mode === 'saved' ? 'active' : ''}`}
                  onClick={() => setMode('saved')}
                >
                  <Archive size={13} /> Saved Checkpoints
                </button>
                <button
                  type="button"
                  className={`seg-btn ${mode === 'live' ? 'active' : ''}`}
                  onClick={() => setMode('live')}
                >
                  <Cpu size={13} /> Live Training (Browser)
                </button>
              </div>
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
            </div>

            <div className="toolbar-group">
              {mode === 'live' && (
                <button type="button" className="btn btn-primary" onClick={handleTrainLive}>
                  <Play size={13} /> Train &amp; Compare Both
                </button>
              )}
              <span className="pill">
                <Database size={11} /> 100% client-side · Zero server
              </span>
            </div>
          </div>

          {mode === 'live' && (
            <div className="note-box">
              Live training runs directly in your browser using JavaScript ports of your Python models. KNN matches NumPy
              exactly; Neural Network weights use a deterministic browser RNG (Mulberry32) instead of NumPy&apos;s PCG64, so
              final metrics can vary slightly from the saved Colab checkpoint.
            </div>
          )}

          {/* Side-by-side Config Cards */}
          <div className="grid-2">
            <KnnConfigCard
              mode={mode}
              savedKey={savedAKey}
              onSavedKeyChange={setSavedAKey}
              config={liveKnnCfg}
              onChange={setLiveKnnCfg}
              runtimeMs={modelA.trainTimeMs}
              subtitle={modelA.subtitle}
            />
            <NeuralConfigCard
              mode={mode}
              savedKey={savedBKey}
              onSavedKeyChange={setSavedBKey}
              config={liveNeuralCfg}
              onChange={setLiveNeuralCfg}
              onSyncPreproc={() =>
                setLiveNeuralCfg({ ...liveNeuralCfg, preproc: { ...liveKnnCfg.preproc } })
              }
              runtimeMs={modelB.trainTimeMs}
              subtitle={modelB.subtitle}
            />
          </div>

          {modelB.diverged && (
            <div className="note-box warn">
              <AlertTriangle size={16} />
              <span>
                <strong>Model B diverged during training:</strong> {modelB.divergeReason}. Try lowering the learning rate
                or switching activation/scaling.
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
                    <CartesianGrid strokeDasharray="3 3" stroke="#243044" />
                    <XAxis dataKey="metric" stroke="#93a4be" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} stroke="#93a4be" tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip
                      contentStyle={{
                        background: '#121824',
                        border: '1px solid #32425d',
                        borderRadius: 8,
                        fontSize: 12,
                      }}
                      formatter={(v: number) => `${v.toFixed(1)}%`}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="ModelA" name="Model A (KNN)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="ModelB" name="Model B (Neural)" fill="#a78bfa" radius={[4, 4, 0, 0]} />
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
                <ConfusionMatrix title="Model A (KNN)" accent="a" metrics={mA} />
                <ConfusionMatrix title="Model B (Neural)" accent="b" metrics={mB} />
              </div>
            </div>
          </div>

          {/* Diagnostic Curves (shown when live or loss history present) */}
          {(modelA.kCurve || lossData.length > 0) && (
            <div className="grid-2">
              {modelA.kCurve && (
                <div className="card">
                  <div className="card-head">
                    <div>
                      <h3 className="card-title">KNN Validation K-Sweep ({modelA.preprocId})</h3>
                      <p className="card-sub">Instant sweep across odd K = 1..25 on the validation set</p>
                    </div>
                  </div>
                  <div style={{ width: '100%', height: 220 }}>
                    <ResponsiveContainer>
                      <LineChart
                        data={modelA.kCurve.map((p) => ({
                          k: p.k,
                          F1: Number((p.valF1 * 100).toFixed(2)),
                          Accuracy: Number((p.valAcc * 100).toFixed(2)),
                        }))}
                        margin={{ top: 8, right: 12, left: -12, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#243044" />
                        <XAxis dataKey="k" stroke="#93a4be" tick={{ fontSize: 11 }} />
                        <YAxis domain={[50, 100]} stroke="#93a4be" tick={{ fontSize: 11 }} unit="%" />
                        <Tooltip
                          contentStyle={{
                            background: '#121824',
                            border: '1px solid #32425d',
                            borderRadius: 8,
                            fontSize: 12,
                          }}
                          formatter={(v: number) => `${v.toFixed(1)}%`}
                        />
                        <Legend wrapperStyle={{ fontSize: 12 }} />
                        <Line type="monotone" dataKey="Accuracy" stroke="#38bdf8" strokeWidth={2} dot={{ r: 3 }} />
                        <Line type="monotone" dataKey="F1" stroke="#34d399" strokeWidth={2} dot={{ r: 3 }} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {lossData.length > 0 && (
                <div className="card" style={!modelA.kCurve ? { gridColumn: '1 / -1' } : undefined}>
                  <div className="card-head">
                    <div>
                      <h3 className="card-title">Model B Training Loss Curve</h3>
                      <p className="card-sub">
                        {modelB.lossLabel || 'Loss'} across {modelB.lossHistory?.length} epochs (final:{' '}
                        <span className="mono">
                          {modelB.lossHistory && modelB.lossHistory.length > 0
                            ? modelB.lossHistory[modelB.lossHistory.length - 1].toFixed(4)
                            : '—'}
                        </span>)
                      </p>
                    </div>
                  </div>
                  <div style={{ width: '100%', height: 220 }}>
                    <ResponsiveContainer>
                      <LineChart data={lossData} margin={{ top: 8, right: 12, left: -8, bottom: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#243044" />
                        <XAxis dataKey="epoch" stroke="#93a4be" tick={{ fontSize: 11 }} />
                        <YAxis stroke="#93a4be" tick={{ fontSize: 11 }} />
                        <Tooltip
                          contentStyle={{
                            background: '#121824',
                            border: '1px solid #32425d',
                            borderRadius: 8,
                            fontSize: 12,
                          }}
                        />
                        <Line
                          type="monotone"
                          dataKey="loss"
                          name={modelB.lossLabel || 'Loss'}
                          stroke="#a78bfa"
                          strokeWidth={2}
                          dot={false}
                        />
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
