import React, { useMemo, useRef, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowUpDown, Download, Layers, Play, Search, Square } from 'lucide-react';
import {
  DatasetPayload,
  EncodingMethod,
  KnnConfig,
  KSelectionMethod,
  MissingMethod,
  MlpActivation,
  NeuralConfig,
  ScalingMethod,
  SingleUnitActivation,
} from '../ml/types';
import { runLiveKnn, runLiveNeural } from '../ml/engine';

type SweepTarget = 'both' | 'knn' | 'neural';
type SortMetric = 'accuracy' | 'f1_c1' | 'macro_f1' | 'roc_auc';
type EvalSplit = 'val' | 'test';

interface SweepRow {
  expId: string;
  missing: MissingMethod;
  encoding: EncodingMethod;
  scaling: ScalingMethod;
  nFeatures: number;
  nTrainUsed: number;
  knnAcc: number | null;
  knnF1: number | null;
  knnMacroF1: number | null;
  knnAuc: number | null;
  knnMs: number | null;
  nnAcc: number | null;
  nnF1: number | null;
  nnMacroF1: number | null;
  nnAuc: number | null;
  nnLoss: number | null;
  nnMs: number | null;
  nnDiverged: boolean;
}

const ALL_M: MissingMethod[] = ['M1', 'M2', 'M3'];
const ALL_E: EncodingMethod[] = ['E1', 'E2', 'E3'];
const ALL_S: ScalingMethod[] = ['S1', 'S2', 'S3', 'S4'];

const M_DESC: Record<MissingMethod, string> = {
  M1: 'Mean/Mode',
  M2: 'Median/Mode',
  M3: 'Drop rows',
};
const E_DESC: Record<EncodingMethod, string> = {
  E1: 'One-Hot All',
  E2: 'Label',
  E3: 'Mixed',
};
const S_DESC: Record<ScalingMethod, string> = {
  S1: 'Min-Max',
  S2: 'Z-Score',
  S3: 'Robust',
  S4: 'L2 Norm',
};

function fmtPct(v: number | null) {
  return v === null ? '—' : `${(v * 100).toFixed(1)}%`;
}

function fmtDec(v: number | null) {
  return v === null ? '—' : v.toFixed(4);
}

function avgNums(vals: (number | null)[]): number | null {
  const f = vals.filter((v): v is number => v !== null && Number.isFinite(v));
  if (f.length === 0) return null;
  return f.reduce((a, b) => a + b, 0) / f.length;
}

export const SweepTab: React.FC<{ dataset: DatasetPayload }> = ({ dataset }) => {
  const [target, setTarget] = useState<SweepTarget>('both');
  const [evalSplit, setEvalSplit] = useState<EvalSplit>('val');
  const [rankMetric, setRankMetric] = useState<SortMetric>('f1_c1');

  const [selectedM, setSelectedM] = useState<MissingMethod[]>([...ALL_M]);
  const [selectedE, setSelectedE] = useState<EncodingMethod[]>([...ALL_E]);
  const [selectedS, setSelectedS] = useState<ScalingMethod[]>([...ALL_S]);

  const [knnCfg, setKnnCfg] = useState<Omit<KnnConfig, 'preproc'>>({
    k: 11,
    metric: 'manhattan',
    kMethod: 'manual',
  });
  const [nnCfg, setNnCfg] = useState<Omit<NeuralConfig, 'preproc'>>({
    variant: 'mlp3',
    hiddenNeurons: 3,
    mlpActivation: 'relu',
    singleActivation: 'Leaky ReLU',
    lr: 0.5,
    epochs: 300,
    threshold: 0.5,
    seed: 42,
  });

  const [rows, setRows] = useState<SweepRow[]>([]);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState({ done: 0, total: 0, current: '' });
  const [query, setQuery] = useState('');
  const [sortCol, setSortCol] = useState<string>('bestScore');
  const [sortDesc, setSortDesc] = useState(true);
  const cancelRef = useRef(false);

  const combos = useMemo(() => {
    const list: Array<{ m: MissingMethod; e: EncodingMethod; s: ScalingMethod }> = [];
    for (const m of ALL_M) {
      if (!selectedM.includes(m)) continue;
      for (const e of ALL_E) {
        if (!selectedE.includes(e)) continue;
        for (const s of ALL_S) {
          if (!selectedS.includes(s)) continue;
          list.push({ m, e, s });
        }
      }
    }
    return list;
  }, [selectedM, selectedE, selectedS]);

  const toggleItem = <T extends string>(arr: T[], item: T, setter: (next: T[]) => void) => {
    if (arr.includes(item)) {
      if (arr.length > 1) setter(arr.filter((x) => x !== item));
    } else {
      setter([...arr, item]);
    }
  };

  const runSweep = () => {
    if (combos.length === 0) return;
    cancelRef.current = false;
    setRunning(true);
    setRows([]);
    setProgress({ done: 0, total: combos.length, current: '' });

    const collected: SweepRow[] = [];
    let idx = 0;

    const step = () => {
      if (cancelRef.current || idx >= combos.length) {
        setRunning(false);
        return;
      }
      const { m, e, s } = combos[idx];
      const expId = `${m}_${e}_${s}`;
      const preproc = { missing: m, encoding: e, scaling: s };
      setProgress({ done: idx, total: combos.length, current: expId });

      let nFeatures = 0;
      let nTrainUsed = 0;
      let knnAcc: number | null = null;
      let knnF1: number | null = null;
      let knnMacroF1: number | null = null;
      let knnAuc: number | null = null;
      let knnMs: number | null = null;

      let nnAcc: number | null = null;
      let nnF1: number | null = null;
      let nnMacroF1: number | null = null;
      let nnAuc: number | null = null;
      let nnLoss: number | null = null;
      let nnMs: number | null = null;
      let nnDiverged = false;

      if (target === 'both' || target === 'knn') {
        const kr = runLiveKnn(dataset, { ...knnCfg, preproc });
        const km = evalSplit === 'test' ? kr.testMetrics : kr.valMetrics;
        nFeatures = kr.featureNames.length;
        nTrainUsed = kr.nTrainUsed;
        knnAcc = km.accuracy;
        knnF1 = km.f1_c1;
        knnMacroF1 = km.macro_f1;
        knnAuc = km.roc_auc;
        knnMs = kr.trainTimeMs;
      }

      if (target === 'both' || target === 'neural') {
        const nr = runLiveNeural(dataset, { ...nnCfg, preproc });
        const nm = evalSplit === 'test' ? nr.testMetrics : nr.valMetrics;
        nFeatures = nr.featureNames.length;
        nTrainUsed = nr.nTrainUsed;
        nnAcc = nm.accuracy;
        nnF1 = nm.f1_c1;
        nnMacroF1 = nm.macro_f1;
        nnAuc = nm.roc_auc;
        nnLoss = nr.lossHistory && nr.lossHistory.length > 0 ? nr.lossHistory[nr.lossHistory.length - 1] : null;
        nnMs = nr.trainTimeMs;
        nnDiverged = Boolean(nr.diverged);
      }

      collected.push({
        expId,
        missing: m,
        encoding: e,
        scaling: s,
        nFeatures,
        nTrainUsed,
        knnAcc,
        knnF1,
        knnMacroF1,
        knnAuc,
        knnMs,
        nnAcc,
        nnF1,
        nnMacroF1,
        nnAuc,
        nnLoss,
        nnMs,
        nnDiverged,
      });

      idx += 1;
      setRows([...collected]);
      setProgress({ done: idx, total: combos.length, current: expId });
      window.setTimeout(step, 0);
    };

    window.setTimeout(step, 10);
  };

  const stopSweep = () => {
    cancelRef.current = true;
    setRunning(false);
  };

  const getScore = (r: SweepRow, who: 'knn' | 'nn'): number | null => {
    if (who === 'knn') {
      if (rankMetric === 'accuracy') return r.knnAcc;
      if (rankMetric === 'f1_c1') return r.knnF1;
      if (rankMetric === 'macro_f1') return r.knnMacroF1;
      return r.knnAuc;
    }
    if (rankMetric === 'accuracy') return r.nnAcc;
    if (rankMetric === 'f1_c1') return r.nnF1;
    if (rankMetric === 'macro_f1') return r.nnMacroF1;
    return r.nnAuc;
  };

  const bestKnn = useMemo(() => {
    const valid = rows.filter((r) => getScore(r, 'knn') !== null);
    if (valid.length === 0) return null;
    return valid.reduce((best, cur) => ((getScore(cur, 'knn') ?? -1) > (getScore(best, 'knn') ?? -1) ? cur : best));
  }, [rows, rankMetric]); // eslint-disable-line react-hooks/exhaustive-deps

  const bestNn = useMemo(() => {
    const valid = rows.filter((r) => getScore(r, 'nn') !== null && !r.nnDiverged);
    if (valid.length === 0) return null;
    return valid.reduce((best, cur) => ((getScore(cur, 'nn') ?? -1) > (getScore(best, 'nn') ?? -1) ? cur : best));
  }, [rows, rankMetric]); // eslint-disable-line react-hooks/exhaustive-deps

  const chartData = useMemo(() => {
    const scored = [...rows].map((r) => {
      const ks = getScore(r, 'knn');
      const ns = getScore(r, 'nn');
      const best = Math.max(ks ?? -1, ns ?? -1);
      return { r, ks, ns, best };
    });
    scored.sort((a, b) => b.best - a.best);
    return scored.slice(0, 12).map(({ r, ks, ns }) => ({
      name: r.expId,
      KNN: ks !== null ? Number((ks * 100).toFixed(2)) : undefined,
      Neural: ns !== null ? Number((ns * 100).toFixed(2)) : undefined,
    }));
  }, [rows, rankMetric]); // eslint-disable-line react-hooks/exhaustive-deps

  const factorSummary = useMemo(() => {
    const makeGroup = (label: string, values: string[], key: 'missing' | 'encoding' | 'scaling', descs: Record<string, string>) =>
      values.map((v) => {
        const sub = rows.filter((r) => r[key] === v);
        return {
          group: label,
          code: v,
          desc: descs[v],
          count: sub.length,
          knnAvg: avgNums(sub.map((r) => getScore(r, 'knn'))),
          nnAvg: avgNums(sub.map((r) => (r.nnDiverged ? null : getScore(r, 'nn')))),
        };
      }).filter((g) => g.count > 0);
    return [
      ...makeGroup('Missing', ALL_M, 'missing', M_DESC),
      ...makeGroup('Encoding', ALL_E, 'encoding', E_DESC),
      ...makeGroup('Scaling', ALL_S, 'scaling', S_DESC),
    ];
  }, [rows, rankMetric]); // eslint-disable-line react-hooks/exhaustive-deps

  const tableRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = q
      ? rows.filter((r) => r.expId.toLowerCase().includes(q) || r.missing.toLowerCase().includes(q) || r.encoding.toLowerCase().includes(q) || r.scaling.toLowerCase().includes(q))
      : rows;
    return [...filtered].sort((a, b) => {
      const getVal = (r: SweepRow): number | string | null => {
        if (sortCol === 'bestScore') return Math.max(getScore(r, 'knn') ?? -1, getScore(r, 'nn') ?? -1);
        return (r as any)[sortCol];
      };
      const av = getVal(a);
      const bv = getVal(b);
      if (av === null || av === undefined) return 1;
      if (bv === null || bv === undefined) return -1;
      if (typeof av === 'number' && typeof bv === 'number') return sortDesc ? bv - av : av - bv;
      return sortDesc ? String(bv).localeCompare(String(av)) : String(av).localeCompare(String(bv));
    });
  }, [rows, query, sortCol, sortDesc, rankMetric]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleSort = (col: string) => {
    if (sortCol === col) setSortDesc(!sortDesc);
    else {
      setSortCol(col);
      setSortDesc(true);
    }
  };

  const downloadCsv = () => {
    const headers = [
      'exp_id', 'missing', 'encoding', 'scaling', 'n_features', 'n_train_used', 'split',
      'knn_acc', 'knn_f1_c1', 'knn_macro_f1', 'knn_roc_auc',
      'nn_acc', 'nn_f1_c1', 'nn_macro_f1', 'nn_roc_auc', 'nn_final_loss', 'nn_diverged',
    ];
    const lines = [headers.join(',')];
    for (const r of tableRows) {
      lines.push([
        r.expId, r.missing, r.encoding, r.scaling, r.nFeatures, r.nTrainUsed, evalSplit,
        r.knnAcc ?? '', r.knnF1 ?? '', r.knnMacroF1 ?? '', r.knnAuc ?? '',
        r.nnAcc ?? '', r.nnF1 ?? '', r.nnMacroF1 ?? '', r.nnAuc ?? '', r.nnLoss ?? '', r.nnDiverged,
      ].join(','));
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `preprocessing_sweep_${evalSplit}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const metricLabel =
    rankMetric === 'accuracy' ? 'Accuracy' : rankMetric === 'f1_c1' ? 'Survivor F1 (C1)' : rankMetric === 'macro_f1' ? 'Macro-F1' : 'ROC-AUC';
  const pctDone = progress.total > 0 ? Math.round((progress.done / progress.total) * 100) : 0;

  return (
    <div className="stack-16">
      <div className="card">
        <div className="card-head" style={{ flexWrap: 'wrap' }}>
          <div>
            <h2 className="card-title">
              <Layers size={16} color="var(--model-a)" /> Configurable Preprocessing Sweep
            </h2>
            <p className="card-sub">
              Pick <strong>your own</strong> KNN and/or Neural Network settings, then test them across up to all{' '}
              <strong>36 preprocessing combinations</strong> (M1–M3 × E1–E3 × S1–S4). Does not change any saved repo files.
            </p>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
            {running ? (
              <button type="button" className="btn" onClick={stopSweep}>
                <Square size={12} /> Stop
              </button>
            ) : (
              <button type="button" className="btn btn-primary" onClick={runSweep} disabled={combos.length === 0}>
                <Play size={13} /> Run Sweep ({combos.length} combos)
              </button>
            )}
          </div>
        </div>

        {/* Sweep controls row */}
        <div className="grid-3" style={{ marginBottom: 14 }}>
          <div className="field">
            <label>Models to Sweep</label>
            <select value={target} onChange={(e) => setTarget(e.target.value as SweepTarget)}>
              <option value="both">Both (KNN + Neural Network)</option>
              <option value="knn">KNN Only</option>
              <option value="neural">Neural Network Only</option>
            </select>
          </div>
          <div className="field">
            <label>Evaluation Split</label>
            <select value={evalSplit} onChange={(e) => setEvalSplit(e.target.value as EvalSplit)}>
              <option value="val">Validation Set (n=105) — Recommended</option>
              <option value="test">Held-Out Test Set (n=105)</option>
            </select>
          </div>
          <div className="field">
            <label>Rank By Metric</label>
            <select value={rankMetric} onChange={(e) => setRankMetric(e.target.value as SortMetric)}>
              <option value="f1_c1">Survivor F1 (C1)</option>
              <option value="accuracy">Accuracy</option>
              <option value="macro_f1">Macro-F1</option>
              <option value="roc_auc">ROC-AUC</option>
            </select>
          </div>
        </div>

        {/* Preprocessing filter chips */}
        <div className="section-divider">
          <span>Preprocessing Options Included ({combos.length} combinations)</span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setSelectedM([...ALL_M]);
              setSelectedE([...ALL_E]);
              setSelectedS([...ALL_S]);
            }}
          >
            Select All 36
          </button>
        </div>

        <div className="grid-3" style={{ marginBottom: 14 }}>
          <div>
            <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 6 }}>Missing Values</div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {ALL_M.map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`btn btn-sm ${selectedM.includes(m) ? 'btn-primary' : ''}`}
                  onClick={() => toggleItem(selectedM, m, setSelectedM)}
                >
                  {m} ({M_DESC[m]})
                </button>
              ))}
            </div>
          </div>
          <div>
            <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 6 }}>Encoding</div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {ALL_E.map((e) => (
                <button
                  key={e}
                  type="button"
                  className={`btn btn-sm ${selectedE.includes(e) ? 'btn-primary' : ''}`}
                  onClick={() => toggleItem(selectedE, e, setSelectedE)}
                >
                  {e} ({E_DESC[e]})
                </button>
              ))}
            </div>
          </div>
          <div>
            <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 6 }}>Scaling</div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {ALL_S.map((s) => (
                <button
                  key={s}
                  type="button"
                  className={`btn btn-sm ${selectedS.includes(s) ? 'btn-primary' : ''}`}
                  onClick={() => toggleItem(selectedS, s, setSelectedS)}
                >
                  {s} ({S_DESC[s]})
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Custom model configs */}
        <div className="grid-2">
          {(target === 'both' || target === 'knn') && (
            <div className="pred-result" style={{ borderTop: '2px solid var(--model-a)', padding: 14 }}>
              <div style={{ fontSize: 12.5, fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
                <span className="dot a" /> Custom KNN Settings for Sweep
              </div>
              <div className="form-grid-3">
                <div className="field">
                  <label>K Selection</label>
                  <select
                    value={knnCfg.kMethod || 'manual'}
                    onChange={(e) => setKnnCfg({ ...knnCfg, kMethod: e.target.value as KSelectionMethod })}
                  >
                    <option value="manual">Manual K</option>
                    <option value="val">Auto — Val Set</option>
                    <option value="cv5">Auto — 5-Fold CV</option>
                  </select>
                </div>
                <div className="field">
                  <label>
                    <span>Neighbors (K)</span>
                    <span className="mono" style={{ color: 'var(--model-a)' }}>K = {knnCfg.k}</span>
                  </label>
                  <input
                    type="range"
                    min={1}
                    max={25}
                    step={2}
                    disabled={(knnCfg.kMethod || 'manual') !== 'manual'}
                    value={knnCfg.k}
                    onChange={(e) => setKnnCfg({ ...knnCfg, k: Number(e.target.value) })}
                    style={{ opacity: (knnCfg.kMethod || 'manual') === 'manual' ? 1 : 0.45 }}
                  />
                </div>
                <div className="field">
                  <label>Distance Metric</label>
                  <select
                    value={knnCfg.metric}
                    onChange={(e) => setKnnCfg({ ...knnCfg, metric: e.target.value as 'euclidean' | 'manhattan' })}
                  >
                    <option value="manhattan">Manhattan (L1)</option>
                    <option value="euclidean">Euclidean (L2)</option>
                  </select>
                </div>
              </div>
            </div>
          )}

          {(target === 'both' || target === 'neural') && (
            <div className="pred-result" style={{ borderTop: '2px solid var(--model-b)', padding: 14 }}>
              <div style={{ fontSize: 12.5, fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
                <span className="dot b" /> Custom Neural Network Settings for Sweep
              </div>
              <div className="form-grid-3">
                <div className="field">
                  <label>Architecture</label>
                  <select
                    value={nnCfg.variant}
                    onChange={(e) => setNnCfg({ ...nnCfg, variant: e.target.value as 'mlp3' | 'single' })}
                  >
                    <option value="mlp3">1-Hid MLP (BCE)</option>
                    <option value="single">0-Hid Single FF</option>
                  </select>
                </div>
                <div className="field">
                  <label>Activation</label>
                  {nnCfg.variant === 'mlp3' ? (
                    <select
                      value={nnCfg.mlpActivation}
                      onChange={(e) => setNnCfg({ ...nnCfg, mlpActivation: e.target.value as MlpActivation })}
                    >
                      <option value="relu">ReLU</option>
                      <option value="tanh">Tanh</option>
                      <option value="sigmoid">Sigmoid</option>
                      <option value="leaky_relu">Leaky ReLU</option>
                    </select>
                  ) : (
                    <select
                      value={nnCfg.singleActivation}
                      onChange={(e) => setNnCfg({ ...nnCfg, singleActivation: e.target.value as SingleUnitActivation })}
                    >
                      {(['Step', 'Sigmoid', 'Tanh', 'Linear', 'ReLU', 'Leaky ReLU', 'Softsign'] as SingleUnitActivation[]).map((a) => (
                        <option key={a} value={a}>{a}</option>
                      ))}
                    </select>
                  )}
                </div>
                <div className="field">
                  <label>LR</label>
                  <select value={nnCfg.lr} onChange={(e) => setNnCfg({ ...nnCfg, lr: Number(e.target.value) })}>
                    {[0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0].map((v) => (
                      <option key={v} value={v}>{v}</option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label>Epochs</label>
                  <select value={nnCfg.epochs} onChange={(e) => setNnCfg({ ...nnCfg, epochs: Number(e.target.value) })}>
                    {[100, 200, 300, 500, 1000].map((v) => (
                      <option key={v} value={v}>{v}</option>
                    ))}
                  </select>
                </div>
                {nnCfg.variant === 'mlp3' && (
                  <div className="field">
                    <label>Hidden ({nnCfg.hiddenNeurons})</label>
                    <input
                      type="range"
                      min={1}
                      max={8}
                      step={1}
                      value={nnCfg.hiddenNeurons}
                      onChange={(e) => setNnCfg({ ...nnCfg, hiddenNeurons: Number(e.target.value) })}
                    />
                  </div>
                )}
                <div className="field">
                  <label>Threshold ({nnCfg.threshold.toFixed(2)})</label>
                  <input
                    type="range"
                    min={0.2}
                    max={0.8}
                    step={0.05}
                    value={nnCfg.threshold}
                    onChange={(e) => setNnCfg({ ...nnCfg, threshold: Number(e.target.value) })}
                  />
                </div>
                <div className="field">
                  <label>Seed</label>
                  <input
                    type="number"
                    value={nnCfg.seed}
                    onChange={(e) => setNnCfg({ ...nnCfg, seed: Number(e.target.value) || 0 })}
                  />
                </div>
              </div>
            </div>
          )}
        </div>

        {(running || progress.total > 0) && (
          <div style={{ marginTop: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 6 }}>
              <span style={{ color: 'var(--text-muted)' }}>
                {running ? `Running ${progress.current}…` : `Finished ${progress.done} of ${progress.total} combinations`}
              </span>
              <span className="mono">{progress.done}/{progress.total} ({pctDone}%)</span>
            </div>
            <div className="prob-bar-track">
              <div
                className="prob-bar-fill"
                style={{
                  width: `${pctDone}%`,
                  background: 'linear-gradient(90deg, #3291ff, #a78bfa)',
                }}
              />
            </div>
          </div>
        )}
      </div>

      {/* Winners summary */}
      {rows.length > 0 && (
        <div className="grid-2">
          {bestKnn && (
            <div className="card accent-a">
              <div className="card-head" style={{ marginBottom: 6 }}>
                <div>
                  <h3 className="card-title"><span className="dot a" /> Best Preprocessing for Your KNN</h3>
                  <p className="card-sub">K={knnCfg.k}, {knnCfg.metric} · {evalSplit.toUpperCase()} set</p>
                </div>
                <span className="pill a mono">{bestKnn.expId}</span>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, fontSize: 12.5 }}>
                <span>Acc: <strong className="mono">{fmtPct(bestKnn.knnAcc)}</strong></span>
                <span>F1 (C1): <strong className="mono">{fmtPct(bestKnn.knnF1)}</strong></span>
                <span>Macro-F1: <strong className="mono">{fmtPct(bestKnn.knnMacroF1)}</strong></span>
                <span>AUC: <strong className="mono">{fmtDec(bestKnn.knnAuc)}</strong></span>
              </div>
            </div>
          )}

          {bestNn && (
            <div className="card accent-b">
              <div className="card-head" style={{ marginBottom: 6 }}>
                <div>
                  <h3 className="card-title"><span className="dot b" /> Best Preprocessing for Your Neural Net</h3>
                  <p className="card-sub">
                    {nnCfg.variant === 'mlp3' ? `MLP (${nnCfg.hiddenNeurons}, ${nnCfg.mlpActivation})` : `Single FF (${nnCfg.singleActivation})`} · LR={nnCfg.lr}, EP={nnCfg.epochs}
                  </p>
                </div>
                <span className="pill b mono">{bestNn.expId}</span>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, fontSize: 12.5 }}>
                <span>Acc: <strong className="mono">{fmtPct(bestNn.nnAcc)}</strong></span>
                <span>F1 (C1): <strong className="mono">{fmtPct(bestNn.nnF1)}</strong></span>
                <span>Macro-F1: <strong className="mono">{fmtPct(bestNn.nnMacroF1)}</strong></span>
                <span>AUC: <strong className="mono">{fmtDec(bestNn.nnAuc)}</strong></span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Charts + Ablation Averages */}
      {rows.length > 0 && (
        <div className="grid-2">
          <div className="card">
            <div className="card-head">
              <div>
                <h3 className="card-title">Top 12 Preprocessing Combos ({metricLabel})</h3>
                <p className="card-sub">Ranked on {evalSplit === 'test' ? 'Test' : 'Validation'} set (n=105)</p>
              </div>
            </div>
            <div style={{ width: '100%', height: 280 }}>
              <ResponsiveContainer>
                <BarChart data={chartData} margin={{ top: 8, right: 10, left: -12, bottom: 26 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#222222" />
                  <XAxis dataKey="name" stroke="#888888" tick={{ fontSize: 10 }} angle={-32} textAnchor="end" interval={0} />
                  <YAxis domain={[40, 100]} stroke="#888888" tick={{ fontSize: 11 }} unit="%" />
                  <Tooltip
                    contentStyle={{ background: '#0a0a0a', border: '1px solid #333333', borderRadius: 8, fontSize: 12 }}
                    formatter={(v: number) => `${v.toFixed(1)}%`}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  {(target === 'both' || target === 'knn') && <Bar dataKey="KNN" fill="#3291ff" radius={[3, 3, 0, 0]} />}
                  {(target === 'both' || target === 'neural') && <Bar dataKey="Neural" fill="#a78bfa" radius={[3, 3, 0, 0]} />}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card">
            <div className="card-head">
              <div>
                <h3 className="card-title">Average Score by Method ({metricLabel})</h3>
                <p className="card-sub">Quick ablation summary across the completed combinations</p>
              </div>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>Option</th>
                    <th>Count</th>
                    {(target === 'both' || target === 'knn') && <th>KNN Avg</th>}
                    {(target === 'both' || target === 'neural') && <th>Neural Avg</th>}
                  </tr>
                </thead>
                <tbody>
                  {factorSummary.map((f) => (
                    <tr key={`${f.group}_${f.code}`}>
                      <td style={{ color: 'var(--text-dim)' }}>{f.group}</td>
                      <td><strong className="mono">{f.code}</strong> <span style={{ color: 'var(--text-muted)' }}>({f.desc})</span></td>
                      <td className="mono">{f.count}</td>
                      {(target === 'both' || target === 'knn') && <td className="mono" style={{ color: 'var(--model-a)' }}>{fmtPct(f.knnAvg)}</td>}
                      {(target === 'both' || target === 'neural') && <td className="mono" style={{ color: 'var(--model-b)' }}>{fmtPct(f.nnAvg)}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Full results table */}
      {rows.length > 0 && (
        <div className="card">
          <div className="card-head" style={{ flexWrap: 'wrap' }}>
            <div>
              <h3 className="card-title">Full Sweep Results ({tableRows.length} rows)</h3>
              <p className="card-sub">Click any column header to sort · Export results as CSV for your report</p>
            </div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              <div style={{ position: 'relative', minWidth: 190 }}>
                <Search size={13} style={{ position: 'absolute', left: 9, top: '50%', transform: 'translateY(-50%)', color: 'var(--text-dim)' }} />
                <input
                  type="text"
                  placeholder="Filter e.g. M3, E1, S2..."
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  style={{
                    width: '100%',
                    background: 'var(--surface-2)',
                    border: '1px solid var(--border)',
                    borderRadius: 7,
                    padding: '6px 10px 6px 28px',
                    fontSize: 12,
                    outline: 'none',
                  }}
                />
              </div>
              <button type="button" className="btn btn-sm" onClick={downloadCsv}>
                <Download size={12} /> Download CSV
              </button>
            </div>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th onClick={() => handleSort('expId')}>Pipeline <ArrowUpDown size={11} /></th>
                  <th onClick={() => handleSort('nFeatures')}>Feats <ArrowUpDown size={11} /></th>
                  <th onClick={() => handleSort('nTrainUsed')}>Train n <ArrowUpDown size={11} /></th>
                  {(target === 'both' || target === 'knn') && (
                    <>
                      <th onClick={() => handleSort('knnAcc')}>KNN Acc <ArrowUpDown size={11} /></th>
                      <th onClick={() => handleSort('knnF1')}>KNN F1 <ArrowUpDown size={11} /></th>
                      <th onClick={() => handleSort('knnMacroF1')}>KNN Macro <ArrowUpDown size={11} /></th>
                      <th onClick={() => handleSort('knnAuc')}>KNN AUC <ArrowUpDown size={11} /></th>
                    </>
                  )}
                  {(target === 'both' || target === 'neural') && (
                    <>
                      <th onClick={() => handleSort('nnAcc')}>NN Acc <ArrowUpDown size={11} /></th>
                      <th onClick={() => handleSort('nnF1')}>NN F1 <ArrowUpDown size={11} /></th>
                      <th onClick={() => handleSort('nnMacroF1')}>NN Macro <ArrowUpDown size={11} /></th>
                      <th onClick={() => handleSort('nnAuc')}>NN AUC <ArrowUpDown size={11} /></th>
                      <th onClick={() => handleSort('nnLoss')}>NN Loss <ArrowUpDown size={11} /></th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody>
                {tableRows.map((r) => (
                  <tr key={r.expId}>
                    <td className="mono"><strong>{r.expId}</strong></td>
                    <td className="mono">{r.nFeatures}</td>
                    <td className="mono">{r.nTrainUsed}</td>
                    {(target === 'both' || target === 'knn') && (
                      <>
                        <td className="mono">{fmtPct(r.knnAcc)}</td>
                        <td className="mono" style={{ color: 'var(--model-a)' }}>{fmtPct(r.knnF1)}</td>
                        <td className="mono">{fmtPct(r.knnMacroF1)}</td>
                        <td className="mono">{fmtDec(r.knnAuc)}</td>
                      </>
                    )}
                    {(target === 'both' || target === 'neural') && (
                      <>
                        <td className="mono">{fmtPct(r.nnAcc)}</td>
                        <td className="mono" style={{ color: r.nnDiverged ? 'var(--bad)' : 'var(--model-b)' }}>
                          {r.nnDiverged ? 'DIVERGED' : fmtPct(r.nnF1)}
                        </td>
                        <td className="mono">{fmtPct(r.nnMacroF1)}</td>
                        <td className="mono">{fmtDec(r.nnAuc)}</td>
                        <td className="mono">{fmtDec(r.nnLoss)}</td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
