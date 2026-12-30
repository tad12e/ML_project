import React, { useMemo, useState, useRef } from 'react';
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
} from 'recharts';
import {
  Sparkles, Search, ArrowUpDown, Download, Play, Square, Trophy, SlidersHorizontal, Layers,
} from 'lucide-react';
import type {
  DatasetPayload, EncodingMethod, FullGridPayload, KnnMetric, KSelectionMethod,
  MissingMethod, MlpActivation, ModelSlotState, NeuralVariant, ScalingMethod, SingleUnitActivation,
} from '../ml/types';
import {
  MISSING_OPTIONS, ENCODING_OPTIONS, SCALING_OPTIONS, FF_ACTIVATIONS, MLP_ACTIVATIONS,
  trainKnn, trainNeural,
} from '../ml/engine';

interface GridRow {
  id: string;
  family: 'knn' | 'ff' | 'mlp';
  familyLabel: string;
  preprocId: string;
  m: MissingMethod;
  e: EncodingMethod;
  s: ScalingMethod;
  nFeatures: number;
  nTrain: number;
  setting: string;
  metric: KnnMetric | null;
  k: number | null;
  activation: string;
  lr: number | null;
  epochs: number | null;
  valAcc: number;
  valF1: number;
  valMacroF1: number;
  valAuc: number | null;
  testAcc: number;
  testF1: number;
  testMacroF1: number;
  testAuc: number | null;
  gapF1: number;
  gapAcc: number;
  cvAcc: number | null;
  cvF1: number | null;
  finalLoss: number | null;
  diverged: boolean;
}

const fmtPct = (v: number | null | undefined): string => (v == null || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(1)}%`);
const fmtDec = (v: number | null | undefined): string => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(4));
const avg = (arr: (number | null)[]): number | null => {
  const valid = arr.filter((x): x is number => x != null && Number.isFinite(x));
  return valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : null;
};

function expandGrid(fullGrid: FullGridPayload | null): GridRow[] {
  if (!fullGrid) return [];
  const rows: GridRow[] = [];
  const { preprocs, knn_metrics, ff_activations, mlp_activations, knn, ff, mlp } = fullGrid;

  for (const r of knn) {
    const p = preprocs[r[0] as number];
    const metric = knn_metrics[r[1] as number];
    const k = r[2] as number;
    rows.push({
      id: `KNN_${p.id}_${metric}_K${k}`,
      family: 'knn', familyLabel: 'KNN',
      preprocId: p.id, m: p.m, e: p.e, s: p.s,
      nFeatures: p.n_features, nTrain: p.n_train,
      setting: `${metric} · K=${k}`, metric, k,
      activation: '—', lr: null, epochs: null,
      valAcc: r[3] as number, valF1: r[4] as number, valMacroF1: r[5] as number, valAuc: r[6],
      testAcc: r[13] as number, testF1: r[14] as number, testMacroF1: r[15] as number, testAuc: r[16],
      gapF1: Math.abs((r[4] as number) - (r[14] as number)),
      gapAcc: Math.abs((r[3] as number) - (r[13] as number)),
      cvAcc: r[23], cvF1: r[24],
      finalLoss: null, diverged: false,
    });
  }

  for (const r of ff) {
    const p = preprocs[r[0] as number];
    const act = ff_activations[r[1] as number];
    const lr = r[2] as number;
    const ep = r[3] as number;
    rows.push({
      id: `FF_${p.id}_${act}_LR${lr}_EP${ep}`,
      family: 'ff', familyLabel: 'Single FF',
      preprocId: p.id, m: p.m, e: p.e, s: p.s,
      nFeatures: p.n_features, nTrain: p.n_train,
      setting: `${act} · LR=${lr} · EP=${ep}`, metric: null, k: null,
      activation: act, lr, epochs: ep,
      valAcc: r[4] as number, valF1: r[5] as number, valMacroF1: r[6] as number, valAuc: r[7],
      testAcc: r[14] as number, testF1: r[15] as number, testMacroF1: r[16] as number, testAuc: r[17],
      gapF1: Math.abs((r[5] as number) - (r[15] as number)),
      gapAcc: Math.abs((r[4] as number) - (r[14] as number)),
      cvAcc: null, cvF1: null,
      finalLoss: r[24], diverged: r[25] === 1,
    });
  }

  for (const r of mlp) {
    const p = preprocs[r[0] as number];
    const act = mlp_activations[r[1] as number];
    const lr = r[2] as number;
    const ep = r[3] as number;
    rows.push({
      id: `MLP3_${p.id}_${act}_LR${lr}_EP${ep}`,
      family: 'mlp', familyLabel: 'MLP-3',
      preprocId: p.id, m: p.m, e: p.e, s: p.s,
      nFeatures: p.n_features, nTrain: p.n_train,
      setting: `${act} · LR=${lr} · EP=${ep}`, metric: null, k: null,
      activation: act, lr, epochs: ep,
      valAcc: r[4] as number, valF1: r[5] as number, valMacroF1: r[6] as number, valAuc: r[7],
      testAcc: r[14] as number, testF1: r[15] as number, testMacroF1: r[16] as number, testAuc: r[17],
      gapF1: Math.abs((r[5] as number) - (r[15] as number)),
      gapAcc: Math.abs((r[4] as number) - (r[14] as number)),
      cvAcc: null, cvF1: null,
      finalLoss: r[24], diverged: r[25] === 1,
    });
  }

  return rows;
}

function rowToSlotPatch(row: GridRow): Partial<ModelSlotState> {
  const preproc = { missing: row.m, encoding: row.e, scaling: row.s };
  if (row.family === 'knn') {
    return {
      family: 'knn',
      savedPreset: null,
      knn: { k: row.k || 11, metric: row.metric || 'manhattan', kMethod: 'manual', preproc },
    };
  }
  if (row.family === 'ff') {
    return {
      family: 'neural',
      savedPreset: null,
      neural: {
        variant: 'single', singleActivation: row.activation as SingleUnitActivation, mlpActivation: 'relu',
        hiddenNeurons: 3, lr: row.lr || 0.1, epochs: row.epochs || 100, threshold: 0.5, seed: 42, preproc,
      },
    };
  }
  return {
    family: 'neural',
    savedPreset: null,
    neural: {
      variant: 'mlp3', hiddenNeurons: 3, mlpActivation: row.activation as MlpActivation,
      singleActivation: 'Leaky ReLU', lr: row.lr || 0.5, epochs: row.epochs || 300, threshold: 0.5, seed: 42, preproc,
    },
  };
}

interface LiveRow {
  pid: string;
  m: MissingMethod;
  e: EncodingMethod;
  s: ScalingMethod;
  kSelected?: number;
  kAcc?: number; kF1?: number; kAuc?: number | null;
  nAcc?: number; nF1?: number; nAuc?: number | null; nDiv?: boolean;
}

interface Props {
  fullGrid: FullGridPayload;
  dataset: DatasetPayload;
  onLoadCombo: (slot: 'a' | 'b', patch: Partial<ModelSlotState>) => void;
  onLoadWinnerPair: (a: Partial<ModelSlotState>, b: Partial<ModelSlotState>) => void;
}

export const AllCombinationsTab: React.FC<Props> = ({ fullGrid, dataset, onLoadCombo, onLoadWinnerPair }) => {
  const [mode, setMode] = useState<'grid' | 'live'>('grid');
  const [familyFilter, setFamilyFilter] = useState<'all' | 'knn' | 'neural' | 'ff' | 'mlp'>('all');
  const [mSel, setMSel] = useState<MissingMethod[]>(['M1', 'M2', 'M3']);
  const [eSel, setESel] = useState<EncodingMethod[]>(['E1', 'E2', 'E3']);
  const [sSel, setSSel] = useState<ScalingMethod[]>(['S1', 'S2', 'S3', 'S4']);
  const [knnMetric, setKnnMetric] = useState('all');
  const [knnK, setKnnK] = useState('all');
  const [nnAct, setNnAct] = useState('all');
  const [nnLr, setNnLr] = useState('all');
  const [nnEp, setNnEp] = useState('all');
  const [hideDiverged, setHideDiverged] = useState(true);
  const [split, setSplit] = useState<'val' | 'test'>('val');
  const [rankBy, setRankBy] = useState<'composite' | 'f1' | 'macro_f1' | 'acc' | 'auc' | 'cv_f1' | 'gap'>('f1');
  const [sortDir, setSortDir] = useState<'desc' | 'asc'>('desc');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);
  const PAGE_SIZE = 40;

  const [liveModels, setLiveModels] = useState<'both' | 'knn' | 'neural'>('both');
  const [liveSplit, setLiveSplit] = useState<'val' | 'test'>('val');
  const [liveKnn, setLiveKnn] = useState<{ k: number; metric: KnnMetric; kMethod: KSelectionMethod }>({ k: 11, metric: 'manhattan', kMethod: 'manual' });
  const [liveNn, setLiveNn] = useState<{ variant: NeuralVariant; hiddenNeurons: number; mlpActivation: MlpActivation; singleActivation: SingleUnitActivation; lr: number; epochs: number; threshold: number; seed: number }>({
    variant: 'mlp3', hiddenNeurons: 3, mlpActivation: 'relu', singleActivation: 'Leaky ReLU', lr: 0.5, epochs: 300, threshold: 0.5, seed: 42,
  });
  const [liveRows, setLiveRows] = useState<LiveRow[]>([]);
  const [liveRunning, setLiveRunning] = useState(false);
  const [liveProg, setLiveProg] = useState({ done: 0, total: 0, cur: '' });
  const stopRef = useRef(false);

  const allRows = useMemo(() => expandGrid(fullGrid), [fullGrid]);

  const metricGetter = (row: GridRow): number | null => {
    const isTest = split === 'test';
    if (rankBy === 'acc') return isTest ? row.testAcc : row.valAcc;
    if (rankBy === 'macro_f1') return isTest ? row.testMacroF1 : row.valMacroF1;
    if (rankBy === 'auc') return isTest ? row.testAuc : row.valAuc;
    if (rankBy === 'cv_f1') return row.cvF1;
    if (rankBy === 'gap') return row.gapF1;
    if (rankBy === 'composite') {
      if (row.diverged) return -1;
      const acc = isTest ? row.testAcc : row.valAcc;
      const f1 = isTest ? row.testF1 : row.valF1;
      const mf1 = isTest ? row.testMacroF1 : row.valMacroF1;
      const auc = (isTest ? row.testAuc : row.valAuc) ?? 0.5;
      const stab = Math.max(0, 1 - (row.gapF1 + row.gapAcc));
      return 0.25 * mf1 + 0.25 * f1 + 0.25 * auc + 0.15 * acc + 0.10 * stab;
    }
    return isTest ? row.testF1 : row.valF1;
  };

  const toggleChip = <T extends string>(arr: T[], val: T, setArr: (v: T[]) => void) => {
    if (arr.includes(val)) {
      if (arr.length > 1) setArr(arr.filter((x) => x !== val));
    } else setArr([...arr, val]);
    setPage(0);
  };

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return allRows.filter((r) => {
      if (familyFilter === 'knn' && r.family !== 'knn') return false;
      if (familyFilter === 'neural' && r.family === 'knn') return false;
      if (familyFilter === 'ff' && r.family !== 'ff') return false;
      if (familyFilter === 'mlp' && r.family !== 'mlp') return false;
      if (!mSel.includes(r.m) || !eSel.includes(r.e) || !sSel.includes(r.s)) return false;
      if (hideDiverged && r.diverged) return false;
      if (knnMetric !== 'all' && r.family === 'knn' && r.metric !== knnMetric) return false;
      if (knnK !== 'all' && r.family === 'knn' && String(r.k) !== knnK) return false;
      if (nnAct !== 'all' && r.family !== 'knn' && r.activation !== nnAct) return false;
      if (nnLr !== 'all' && r.family !== 'knn' && String(r.lr) !== nnLr) return false;
      if (nnEp !== 'all' && r.family !== 'knn' && String(r.epochs) !== nnEp) return false;
      if (q && !r.id.toLowerCase().includes(q) && !r.preprocId.toLowerCase().includes(q) && !r.setting.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [allRows, familyFilter, mSel, eSel, sSel, hideDiverged, knnMetric, knnK, nnAct, nnLr, nnEp, search]);

  const sorted = useMemo(() => {
    const mul = sortDir === 'desc' ? -1 : 1;
    return [...filtered].sort((a, b) => {
      const va = metricGetter(a);
      const vb = metricGetter(b);
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      return (va - vb) * mul;
    });
  }, [filtered, split, rankBy, sortDir]);

  const bestKnn = useMemo(() => {
    const list = filtered.filter((r) => r.family === 'knn' && metricGetter(r) != null);
    if (!list.length) return null;
    const lowerBetter = rankBy === 'gap';
    return list.reduce((best, cur) => (lowerBetter ? metricGetter(cur)! < metricGetter(best)! : metricGetter(cur)! > metricGetter(best)!) ? cur : best);
  }, [filtered, split, rankBy]);

  const bestNeural = useMemo(() => {
    const list = filtered.filter((r) => r.family !== 'knn' && !r.diverged && metricGetter(r) != null);
    if (!list.length) return null;
    const lowerBetter = rankBy === 'gap';
    return list.reduce((best, cur) => (lowerBetter ? metricGetter(cur)! < metricGetter(best)! : metricGetter(cur)! > metricGetter(best)!) ? cur : best);
  }, [filtered, split, rankBy]);

  const topChartData = useMemo(() => {
    const knnTop = filtered.filter((r) => r.family === 'knn').sort((a, b) => (metricGetter(b) ?? -1) - (metricGetter(a) ?? -1)).slice(0, 6);
    const nnTop = filtered.filter((r) => r.family !== 'knn' && !r.diverged).sort((a, b) => (metricGetter(b) ?? -1) - (metricGetter(a) ?? -1)).slice(0, 6);
    return [...knnTop, ...nnTop]
      .sort((a, b) => (metricGetter(b) ?? -1) - (metricGetter(a) ?? -1))
      .map((r) => ({
        name: `${r.familyLabel} ${r.preprocId} (${r.family === 'knn' ? `K=${r.k}` : r.activation})`,
        score: metricGetter(r) != null ? Number((metricGetter(r)! * 100).toFixed(2)) : 0,
      }));
  }, [filtered, split, rankBy]);

  const stageAblation = useMemo(() => {
    const group = (label: string, keys: string[], field: 'm' | 'e' | 's') => keys.map((k) => {
      const subset = filtered.filter((r) => r[field] === k);
      return {
        stage: label, option: k, count: subset.length,
        knnAvg: avg(subset.filter((r) => r.family === 'knn').map(metricGetter)),
        nnAvg: avg(subset.filter((r) => r.family !== 'knn' && !r.diverged).map(metricGetter)),
      };
    });
    return [
      ...group('Missing', ['M1', 'M2', 'M3'], 'm'),
      ...group('Encoding', ['E1', 'E2', 'E3'], 'e'),
      ...group('Scaling', ['S1', 'S2', 'S3', 'S4'], 's'),
    ];
  }, [filtered, split, rankBy]);

  const exportCsv = () => {
    const header = ['id', 'family', 'preproc_id', 'missing', 'encoding', 'scaling', 'setting', 'val_acc', 'val_f1_c1', 'val_macro_f1', 'val_roc_auc', 'test_acc', 'test_f1_c1', 'test_macro_f1', 'test_roc_auc', 'cv_f1_c1', 'gap_f1', 'final_loss', 'diverged'].join(',');
    const lines = sorted.slice(0, 2000).map((r) => [
      r.id, r.familyLabel, r.preprocId, r.m, r.e, r.s, `"${r.setting}"`,
      r.valAcc, r.valF1, r.valMacroF1, r.valAuc ?? '',
      r.testAcc, r.testF1, r.testMacroF1, r.testAuc ?? '',
      r.cvF1 ?? '', r.gapF1.toFixed(4), r.finalLoss ?? '', r.diverged,
    ].join(','));
    const blob = new Blob([[header, ...lines].join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `titanic_all_combinations_${split}.csv`; a.click();
    URL.revokeObjectURL(url);
  };

  const runLiveSweep = () => {
    const combos: Array<{ m: MissingMethod; e: EncodingMethod; s: ScalingMethod }> = [];
    for (const m of mSel) for (const e of eSel) for (const s of sSel) combos.push({ m, e, s });
    if (!combos.length) return;
    stopRef.current = false;
    setLiveRunning(true);
    setLiveRows([]);
    setLiveProg({ done: 0, total: combos.length, cur: '' });
    const acc: LiveRow[] = [];
    let i = 0;
    const step = () => {
      if (stopRef.current || i >= combos.length) { setLiveRunning(false); return; }
      const { m, e, s } = combos[i];
      const pid = `${m}_${e}_${s}`;
      const preproc = { missing: m, encoding: e, scaling: s };
      setLiveProg({ done: i, total: combos.length, cur: pid });
      const kRes = (liveModels === 'both' || liveModels === 'knn') ? trainKnn(dataset, { ...liveKnn, preproc }) : null;
      const nRes = (liveModels === 'both' || liveModels === 'neural') ? trainNeural(dataset, { ...liveNn, preproc }) : null;
      const km = kRes ? (liveSplit === 'test' ? kRes.testMetrics : kRes.valMetrics) : null;
      const nm = nRes ? (liveSplit === 'test' ? nRes.testMetrics : nRes.valMetrics) : null;
      acc.push({
        pid, m, e, s,
        kSelected: kRes?.selectedK,
        kAcc: km?.accuracy, kF1: km?.f1_c1, kAuc: km?.roc_auc,
        nAcc: nm?.accuracy, nF1: nm?.f1_c1, nAuc: nm?.roc_auc, nDiv: nRes?.diverged,
      });
      i += 1;
      setLiveRows([...acc]);
      setLiveProg({ done: i, total: combos.length, cur: pid });
      window.setTimeout(step, 0);
    };
    window.setTimeout(step, 10);
  };

  const resetFilters = () => {
    setFamilyFilter('all'); setMSel(['M1', 'M2', 'M3']); setESel(['E1', 'E2', 'E3']); setSSel(['S1', 'S2', 'S3', 'S4']);
    setKnnMetric('all'); setKnnK('all'); setNnAct('all'); setNnLr('all'); setNnEp('all');
    setHideDiverged(true); setSearch(''); setPage(0);
  };

  const rankLabel = rankBy === 'acc' ? 'Accuracy' : rankBy === 'macro_f1' ? 'Macro-F1' : rankBy === 'auc' ? 'ROC-AUC' : rankBy === 'cv_f1' ? '5-Fold CV F1' : rankBy === 'gap' ? 'Val→Test F1 Gap' : rankBy === 'composite' ? 'Composite Score' : 'Survivor F1 (C1)';
  const totalPages = Math.max(1, Math.ceil(sorted.length / PAGE_SIZE));
  const pageRows = sorted.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const allActs = Array.from(new Set([...FF_ACTIVATIONS, ...MLP_ACTIVATIONS.map((a) => a.value)]));
  const overallWinner = bestKnn && bestNeural
    ? ((rankBy === 'gap' ? metricGetter(bestKnn)! < metricGetter(bestNeural)! : metricGetter(bestKnn)! >= metricGetter(bestNeural)!) ? 'KNN' : 'Neural')
    : (bestKnn ? 'KNN' : bestNeural ? 'Neural' : null);

  return (
    <div className="stack-16">
      <div className="toolbar">
        <div className="segmented">
          <button type="button" className={`seg-btn ${mode === 'grid' ? 'active' : ''}`} onClick={() => setMode('grid')}>
            <Layers size={13} /> All Precomputed Combos ({allRows.length.toLocaleString()})
          </button>
          <button type="button" className={`seg-btn ${mode === 'live' ? 'active' : ''}`} onClick={() => setMode('live')}>
            <SlidersHorizontal size={13} /> Custom Live 36-Pipeline Sweep
          </button>
        </div>

        {mode === 'grid' && bestKnn && bestNeural && (
          <button type="button" className="btn btn-primary" onClick={() => onLoadWinnerPair(rowToSlotPatch(bestKnn), rowToSlotPatch(bestNeural))}>
            <Trophy size={14} /> Compare Best KNN vs Best Neural &amp; Choose Winner
          </button>
        )}
      </div>

      {mode === 'grid' && (
        <>
          <div className="card">
            <div className="card-head" style={{ flexWrap: 'wrap' }}>
              <div>
                <h2 className="card-title"><Sparkles size={16} color="var(--model-a)" /> Full Pipeline Space: Preprocessing → Final Settings</h2>
                <p className="card-sub">
                  Instant access to <strong>{allRows.length.toLocaleString()}</strong> Python-evaluated combinations across all <strong>36 preprocessing pipelines</strong> (M1–M3 × E1–E3 × S1–S4) for KNN (720 incl. 5-fold CV), Single-Layer FF (3,024), and MLP-3 (2,304).
                </p>
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <button type="button" className="btn btn-sm" onClick={resetFilters}>Reset Filters</button>
                <button type="button" className="btn btn-sm" onClick={exportCsv}><Download size={12} /> Export CSV</button>
              </div>
            </div>

            <div className="form-grid-4" style={{ marginBottom: 12 }}>
              <div className="field">
                <label>Model Family</label>
                <select value={familyFilter} onChange={(e) => { setFamilyFilter(e.target.value as any); setPage(0); }}>
                  <option value="all">All Models (KNN + FF + MLP-3)</option>
                  <option value="knn">KNN Only (720)</option>
                  <option value="neural">All Neural Networks (5,328)</option>
                  <option value="ff">Single-Layer FF Only (3,024)</option>
                  <option value="mlp">MLP 3-Hidden Only (2,304)</option>
                </select>
              </div>
              <div className="field">
                <label>Evaluation Split</label>
                <select value={split} onChange={(e) => setSplit(e.target.value as 'val' | 'test')}>
                  <option value="val">Validation Set (n=105) — Pick settings here</option>
                  <option value="test">Held-Out Test Set (n=105)</option>
                </select>
              </div>
              <div className="field">
                <label>Rank By Objective</label>
                <select value={rankBy} onChange={(e) => { setRankBy(e.target.value as any); setSortDir(e.target.value === 'gap' ? 'asc' : 'desc'); }}>
                  <option value="composite">Balanced Composite Score</option>
                  <option value="f1">Survivor F1 (C1)</option>
                  <option value="macro_f1">Macro-F1</option>
                  <option value="acc">Accuracy</option>
                  <option value="auc">ROC-AUC</option>
                  <option value="cv_f1">5-Fold CV F1 (KNN only)</option>
                  <option value="gap">Lowest Val→Test Overfit Gap</option>
                </select>
              </div>
              <div className="field">
                <label>Search Pipeline / Setting</label>
                <div style={{ position: 'relative' }}>
                  <Search size={13} style={{ position: 'absolute', left: 9, top: '50%', transform: 'translateY(-50%)', color: 'var(--text-dim)' }} />
                  <input type="text" placeholder="e.g. M3_E3_S2, relu, K11..." value={search} onChange={(e) => { setSearch(e.target.value); setPage(0); }} style={{ paddingLeft: 28 }} />
                </div>
              </div>
            </div>

            <div className="section-divider"><span>Stage 1–3: Preprocessing Filters ({mSel.length * eSel.length * sSel.length} of 36 pipelines)</span></div>
            <div className="grid-3">
              <div>
                <div style={{ fontSize: 11, color: 'var(--text-dim)', marginBottom: 5 }}>Missing Values</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                  {MISSING_OPTIONS.map((o) => (
                    <button key={o.id} type="button" className={`chip-toggle ${mSel.includes(o.id) ? 'active' : ''}`} onClick={() => toggleChip(mSel, o.id, setMSel)}>
                      {o.id} · {o.short}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <div style={{ fontSize: 11, color: 'var(--text-dim)', marginBottom: 5 }}>Encoding</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                  {ENCODING_OPTIONS.map((o) => (
                    <button key={o.id} type="button" className={`chip-toggle ${eSel.includes(o.id) ? 'active' : ''}`} onClick={() => toggleChip(eSel, o.id, setESel)}>
                      {o.id} · {o.short}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <div style={{ fontSize: 11, color: 'var(--text-dim)', marginBottom: 5 }}>Scaling</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                  {SCALING_OPTIONS.map((o) => (
                    <button key={o.id} type="button" className={`chip-toggle ${sSel.includes(o.id) ? 'active' : ''}`} onClick={() => toggleChip(sSel, o.id, setSSel)}>
                      {o.id} · {o.short}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="section-divider"><span>Stage 4: Final Model Hyperparameters</span></div>
            <div className="form-grid-4">
              <div className="field">
                <label>KNN Distance Metric</label>
                <select value={knnMetric} onChange={(e) => { setKnnMetric(e.target.value); setPage(0); }}>
                  <option value="all">All Metrics</option>
                  <option value="manhattan">Manhattan (L1)</option>
                  <option value="euclidean">Euclidean (L2)</option>
                </select>
              </div>
              <div className="field">
                <label>KNN Neighbors (K)</label>
                <select value={knnK} onChange={(e) => { setKnnK(e.target.value); setPage(0); }}>
                  <option value="all">All K (1–19 odd)</option>
                  {[1, 3, 5, 7, 9, 11, 13, 15, 17, 19].map((k) => <option key={k} value={String(k)}>K = {k}</option>)}
                </select>
              </div>
              <div className="field">
                <label>Neural Activation</label>
                <select value={nnAct} onChange={(e) => { setNnAct(e.target.value); setPage(0); }}>
                  <option value="all">All Activations</option>
                  {allActs.map((a) => <option key={a} value={a}>{a}</option>)}
                </select>
              </div>
              <div className="form-grid" style={{ gap: 8 }}>
                <div className="field">
                  <label>LR</label>
                  <select value={nnLr} onChange={(e) => { setNnLr(e.target.value); setPage(0); }}>
                    <option value="all">All</option>
                    {[0.001, 0.01, 0.05, 0.1, 0.5].map((v) => <option key={v} value={String(v)}>{v}</option>)}
                  </select>
                </div>
                <div className="field">
                  <label>Epochs</label>
                  <select value={nnEp} onChange={(e) => { setNnEp(e.target.value); setPage(0); }}>
                    <option value="all">All</option>
                    {[100, 200, 300, 500].map((v) => <option key={v} value={String(v)}>{v}</option>)}
                  </select>
                </div>
              </div>
            </div>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, marginTop: 10, fontSize: 12, color: 'var(--text-muted)', cursor: 'pointer' }}>
              <input type="checkbox" checked={hideDiverged} onChange={(e) => { setHideDiverged(e.target.checked); setPage(0); }} />
              Hide diverged neural network runs
            </label>
          </div>

          {(bestKnn || bestNeural) && (
            <div className="grid-2">
              {bestKnn && (
                <div className="card accent-a">
                  <div className="card-head" style={{ marginBottom: 8 }}>
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <span className="dot a" />
                        <h3 className="card-title">Best KNN Combination</h3>
                        {overallWinner === 'KNN' && <span className="pill good"><Trophy size={10} /> Overall #1</span>}
                      </div>
                      <p className="card-sub mono">{bestKnn.preprocId} · {bestKnn.setting}</p>
                    </div>
                    <div style={{ display: 'flex', gap: 5 }}>
                      <button type="button" className="btn btn-xs btn-a" onClick={() => onLoadCombo('a', rowToSlotPatch(bestKnn))}>→ A</button>
                      <button type="button" className="btn btn-xs btn-b" onClick={() => onLoadCombo('b', rowToSlotPatch(bestKnn))}>→ B</button>
                    </div>
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, fontSize: 12 }}>
                    <span>Val F1: <strong className="mono">{fmtPct(bestKnn.valF1)}</strong></span>
                    <span>Test F1: <strong className="mono" style={{ color: 'var(--model-a)' }}>{fmtPct(bestKnn.testF1)}</strong></span>
                    <span>Test Acc: <strong className="mono">{fmtPct(bestKnn.testAcc)}</strong></span>
                    <span>Test AUC: <strong className="mono">{fmtDec(bestKnn.testAuc)}</strong></span>
                    <span>5-Fold CV F1: <strong className="mono">{fmtPct(bestKnn.cvF1)}</strong></span>
                  </div>
                </div>
              )}
              {bestNeural && (
                <div className="card accent-b">
                  <div className="card-head" style={{ marginBottom: 8 }}>
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <span className="dot b" />
                        <h3 className="card-title">Best Neural Net ({bestNeural.familyLabel})</h3>
                        {overallWinner === 'Neural' && <span className="pill good"><Trophy size={10} /> Overall #1</span>}
                      </div>
                      <p className="card-sub mono">{bestNeural.preprocId} · {bestNeural.setting}</p>
                    </div>
                    <div style={{ display: 'flex', gap: 5 }}>
                      <button type="button" className="btn btn-xs btn-a" onClick={() => onLoadCombo('a', rowToSlotPatch(bestNeural))}>→ A</button>
                      <button type="button" className="btn btn-xs btn-b" onClick={() => onLoadCombo('b', rowToSlotPatch(bestNeural))}>→ B</button>
                    </div>
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, fontSize: 12 }}>
                    <span>Val F1: <strong className="mono">{fmtPct(bestNeural.valF1)}</strong></span>
                    <span>Test F1: <strong className="mono" style={{ color: 'var(--model-b)' }}>{fmtPct(bestNeural.testF1)}</strong></span>
                    <span>Test Acc: <strong className="mono">{fmtPct(bestNeural.testAcc)}</strong></span>
                    <span>Test AUC: <strong className="mono">{fmtDec(bestNeural.testAuc)}</strong></span>
                    <span>Loss: <strong className="mono">{fmtDec(bestNeural.finalLoss)}</strong></span>
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="grid-2">
            <div className="card">
              <div className="card-head">
                <div>
                  <h3 className="card-title">Top KNN vs Neural Net ({rankLabel})</h3>
                  <p className="card-sub">Up to 6 best KNN + 6 best Neural Net from current filter ({split.toUpperCase()})</p>
                </div>
              </div>
              <div style={{ width: '100%', height: 260 }}>
                <ResponsiveContainer>
                  <BarChart data={topChartData} margin={{ top: 8, right: 12, left: -12, bottom: 48 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#22252d" />
                    <XAxis dataKey="name" stroke="#888" tick={{ fontSize: 9.5 }} angle={-32} textAnchor="end" interval={0} />
                    <YAxis domain={[0, 100]} stroke="#888" tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={{ background: '#0c0d10', border: '1px solid #343844', borderRadius: 8, fontSize: 12 }} formatter={(v: number) => `${v.toFixed(2)}%`} />
                    <Bar dataKey="score" name={rankLabel} fill="#34d399" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <div className="card-head">
                <div>
                  <h3 className="card-title">Average Score by Preprocessing Option</h3>
                  <p className="card-sub">Mean {rankLabel} across filtered combinations</p>
                </div>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr><th>Stage</th><th>Option</th><th>Count</th><th>KNN Avg</th><th>Neural Avg</th></tr>
                  </thead>
                  <tbody>
                    {stageAblation.map((s) => (
                      <tr key={`${s.stage}_${s.option}`}>
                        <td style={{ color: 'var(--text-dim)' }}>{s.stage}</td>
                        <td className="mono"><strong>{s.option}</strong></td>
                        <td className="mono">{s.count}</td>
                        <td className="mono" style={{ color: 'var(--model-a)' }}>{fmtPct(s.knnAvg)}</td>
                        <td className="mono" style={{ color: 'var(--model-b)' }}>{fmtPct(s.nnAvg)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-head" style={{ flexWrap: 'wrap' }}>
              <div>
                <h3 className="card-title">All Matching Combinations ({sorted.length.toLocaleString()} of {allRows.length.toLocaleString()})</h3>
                <p className="card-sub">Click <strong>→ A</strong> or <strong>→ B</strong> on any row to load that exact preprocessing + final setting into Compare &amp; Verdict.</p>
              </div>
              <button type="button" className="btn btn-sm" onClick={() => setSortDir(sortDir === 'desc' ? 'asc' : 'desc')}>
                <ArrowUpDown size={12} /> {sortDir === 'desc' ? 'Best first' : 'Lowest first'}
              </button>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>#</th><th>Model</th><th>Pipeline</th><th>Final Setting</th>
                    <th>Val Acc</th><th>Val F1</th><th>Test Acc</th><th>Test F1</th>
                    <th>Test Macro</th><th>Test AUC</th><th>F1 Gap</th><th>CV F1</th><th>Load</th>
                  </tr>
                </thead>
                <tbody>
                  {pageRows.map((r, idx) => (
                    <tr key={r.id} className={page === 0 && idx === 0 ? 'row-best' : ''}>
                      <td className="mono" style={{ color: 'var(--text-dim)' }}>{page * PAGE_SIZE + idx + 1}</td>
                      <td><span className={`pill ${r.family === 'knn' ? 'a' : 'b'}`}>{r.familyLabel}</span></td>
                      <td className="mono"><strong>{r.preprocId}</strong></td>
                      <td className="mono">{r.setting}</td>
                      <td className="mono">{fmtPct(r.valAcc)}</td>
                      <td className="mono">{fmtPct(r.valF1)}</td>
                      <td className="mono">{fmtPct(r.testAcc)}</td>
                      <td className="mono" style={{ color: r.diverged ? 'var(--bad)' : 'var(--good)' }}>{r.diverged ? 'DIV' : fmtPct(r.testF1)}</td>
                      <td className="mono">{fmtPct(r.testMacroF1)}</td>
                      <td className="mono">{fmtDec(r.testAuc)}</td>
                      <td className="mono" style={{ color: r.gapF1 > 0.15 ? 'var(--warn)' : 'var(--text-muted)' }}>{fmtPct(r.gapF1)}</td>
                      <td className="mono">{fmtPct(r.cvF1)}</td>
                      <td>
                        <div style={{ display: 'flex', gap: 4 }}>
                          <button type="button" className="btn btn-xs btn-a" onClick={() => onLoadCombo('a', rowToSlotPatch(r))}>→ A</button>
                          <button type="button" className="btn btn-xs btn-b" onClick={() => onLoadCombo('b', rowToSlotPatch(r))}>→ B</button>
                        </div>
                      </td>
                    </tr>
                  ))}
                  {pageRows.length === 0 && (
                    <tr><td colSpan={13} style={{ textAlign: 'center', color: 'var(--text-dim)', padding: 20 }}>No combinations match your current filters.</td></tr>
                  )}
                </tbody>
              </table>
            </div>
            <div className="pagination">
              <span>Page {page + 1} of {totalPages} · Showing {pageRows.length} rows</span>
              <div style={{ display: 'flex', gap: 6 }}>
                <button type="button" className="btn btn-xs" disabled={page === 0} onClick={() => setPage(0)}>First</button>
                <button type="button" className="btn btn-xs" disabled={page === 0} onClick={() => setPage(page - 1)}>Prev</button>
                <button type="button" className="btn btn-xs" disabled={page >= totalPages - 1} onClick={() => setPage(page + 1)}>Next</button>
                <button type="button" className="btn btn-xs" disabled={page >= totalPages - 1} onClick={() => setPage(totalPages - 1)}>Last</button>
              </div>
            </div>
          </div>
        </>
      )}

      {mode === 'live' && (
        <div className="card">
          <div className="card-head" style={{ flexWrap: 'wrap' }}>
            <div>
              <h2 className="card-title"><SlidersHorizontal size={16} color="var(--model-b)" /> Custom Live 36-Pipeline Sweep</h2>
              <p className="card-sub">Need a custom hidden neuron count (1–8), custom threshold, K=25, or Auto 5-Fold CV? Run it live in your browser across up to 36 preprocessing combinations.</p>
            </div>
            {liveRunning ? (
              <button type="button" className="btn btn-danger" onClick={() => { stopRef.current = true; setLiveRunning(false); }}><Square size={12} /> Stop</button>
            ) : (
              <button type="button" className="btn btn-primary" onClick={runLiveSweep}><Play size={13} /> Run Live Sweep ({mSel.length * eSel.length * sSel.length} pipelines)</button>
            )}
          </div>

          <div className="grid-2" style={{ marginBottom: 14 }}>
            <div className="pred-result" style={{ borderTop: '2px solid var(--model-a)', padding: 14 }}>
              <div style={{ fontWeight: 600, fontSize: 12.5 }}>Custom KNN Settings</div>
              <div className="form-grid-3">
                <div className="field">
                  <label>K Method</label>
                  <select value={liveKnn.kMethod} onChange={(e) => setLiveKnn({ ...liveKnn, kMethod: e.target.value as KSelectionMethod })}>
                    <option value="manual">Manual K</option>
                    <option value="val">Auto Val</option>
                    <option value="cv5">Auto 5-Fold CV</option>
                  </select>
                </div>
                <div className="field">
                  <label>K = {liveKnn.k}</label>
                  <input type="range" min={1} max={25} step={2} value={liveKnn.k} onChange={(e) => setLiveKnn({ ...liveKnn, k: Number(e.target.value) })} />
                </div>
                <div className="field">
                  <label>Metric</label>
                  <select value={liveKnn.metric} onChange={(e) => setLiveKnn({ ...liveKnn, metric: e.target.value as KnnMetric })}>
                    <option value="manhattan">Manhattan</option>
                    <option value="euclidean">Euclidean</option>
                  </select>
                </div>
              </div>
            </div>

            <div className="pred-result" style={{ borderTop: '2px solid var(--model-b)', padding: 14 }}>
              <div style={{ fontWeight: 600, fontSize: 12.5 }}>Custom Neural Settings</div>
              <div className="form-grid-4">
                <div className="field">
                  <label>Arch</label>
                  <select value={liveNn.variant} onChange={(e) => setLiveNn({ ...liveNn, variant: e.target.value as NeuralVariant })}>
                    <option value="mlp3">MLP</option>
                    <option value="single">Single FF</option>
                  </select>
                </div>
                <div className="field">
                  <label>Act</label>
                  {liveNn.variant === 'mlp3' ? (
                    <select value={liveNn.mlpActivation} onChange={(e) => setLiveNn({ ...liveNn, mlpActivation: e.target.value as MlpActivation })}>
                      {MLP_ACTIVATIONS.map((a) => <option key={a.value} value={a.value}>{a.label}</option>)}
                    </select>
                  ) : (
                    <select value={liveNn.singleActivation} onChange={(e) => setLiveNn({ ...liveNn, singleActivation: e.target.value as SingleUnitActivation })}>
                      {FF_ACTIVATIONS.map((a) => <option key={a} value={a}>{a}</option>)}
                    </select>
                  )}
                </div>
                <div className="field">
                  <label>Hidden ({liveNn.hiddenNeurons})</label>
                  <input type="range" min={1} max={8} step={1} disabled={liveNn.variant !== 'mlp3'} value={liveNn.hiddenNeurons} onChange={(e) => setLiveNn({ ...liveNn, hiddenNeurons: Number(e.target.value) })} />
                </div>
                <div className="field">
                  <label>Thr ({liveNn.threshold.toFixed(2)})</label>
                  <input type="range" min={0.2} max={0.8} step={0.05} value={liveNn.threshold} onChange={(e) => setLiveNn({ ...liveNn, threshold: Number(e.target.value) })} />
                </div>
              </div>
              <div className="form-grid-3" style={{ marginTop: 8 }}>
                <div className="field">
                  <label>Models</label>
                  <select value={liveModels} onChange={(e) => setLiveModels(e.target.value as any)}>
                    <option value="both">Both</option>
                    <option value="knn">KNN Only</option>
                    <option value="neural">Neural Only</option>
                  </select>
                </div>
                <div className="field">
                  <label>LR</label>
                  <select value={liveNn.lr} onChange={(e) => setLiveNn({ ...liveNn, lr: Number(e.target.value) })}>
                    {[0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1].map((v) => <option key={v} value={v}>{v}</option>)}
                  </select>
                </div>
                <div className="field">
                  <label>Split</label>
                  <select value={liveSplit} onChange={(e) => setLiveSplit(e.target.value as 'val' | 'test')}>
                    <option value="val">Validation</option>
                    <option value="test">Test</option>
                  </select>
                </div>
              </div>
            </div>
          </div>

          {liveProg.total > 0 && (
            <div style={{ marginBottom: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 5 }}>
                <span>{liveRunning ? `Running ${liveProg.cur}…` : `Finished ${liveProg.done} / ${liveProg.total}`}</span>
                <span className="mono">{Math.round((liveProg.done / liveProg.total) * 100)}%</span>
              </div>
              <div className="prob-bar-track">
                <div className="prob-bar-fill" style={{ width: `${(liveProg.done / liveProg.total) * 100}%`, background: 'linear-gradient(90deg, #3b9eff, #a78bfa)' }} />
              </div>
            </div>
          )}

          {liveRows.length > 0 && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>Pipeline</th><th>KNN K</th><th>KNN Acc</th><th>KNN F1</th><th>KNN AUC</th><th>NN Acc</th><th>NN F1</th><th>NN AUC</th><th>Load</th></tr>
                </thead>
                <tbody>
                  {liveRows.map((r) => (
                    <tr key={r.pid}>
                      <td className="mono"><strong>{r.pid}</strong></td>
                      <td className="mono">{r.kSelected ?? '—'}</td>
                      <td className="mono">{fmtPct(r.kAcc)}</td>
                      <td className="mono" style={{ color: 'var(--model-a)' }}>{fmtPct(r.kF1)}</td>
                      <td className="mono">{fmtDec(r.kAuc)}</td>
                      <td className="mono">{fmtPct(r.nAcc)}</td>
                      <td className="mono" style={{ color: r.nDiv ? 'var(--bad)' : 'var(--model-b)' }}>{r.nDiv ? 'DIV' : fmtPct(r.nF1)}</td>
                      <td className="mono">{fmtDec(r.nAuc)}</td>
                      <td>
                        <div style={{ display: 'flex', gap: 4 }}>
                          <button type="button" className="btn btn-xs btn-a" onClick={() => onLoadCombo('a', { family: 'knn', savedPreset: null, knn: { ...liveKnn, k: r.kSelected || liveKnn.k, preproc: { missing: r.m, encoding: r.e, scaling: r.s } } })}>KNN→A</button>
                          <button type="button" className="btn btn-xs btn-b" onClick={() => onLoadCombo('b', { family: 'neural', savedPreset: null, neural: { ...liveNn, preproc: { missing: r.m, encoding: r.e, scaling: r.s } } })}>NN→B</button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
