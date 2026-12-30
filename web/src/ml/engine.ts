import type {
  DatasetPayload,
  EncodingMethod,
  KnnConfig,
  KnnMetric,
  Metrics,
  MissingMethod,
  MlpActivation,
  NeuralConfig,
  PassengerInput,
  PreprocConfig,
  PreprocParams,
  RunResult,
  SavedModelEntry,
  ScalingMethod,
  SingleUnitActivation,
  TitanicRow,
} from './types';

export const MISSING_OPTIONS: Array<{ id: MissingMethod; short: string; label: string; hint: string }> = [
  { id: 'M1', short: 'Mean/Mode', label: 'M1 — Mean / Mode', hint: 'Fill numeric with mean, categorical with mode' },
  { id: 'M2', short: 'Median/Mode', label: 'M2 — Median / Mode', hint: 'Fill numeric with median, categorical with mode' },
  { id: 'M3', short: 'Drop rows', label: 'M3 — Drop Incomplete', hint: 'Drop training rows with any missing feature' },
];

export const ENCODING_OPTIONS: Array<{ id: EncodingMethod; short: string; label: string; hint: string }> = [
  { id: 'E1', short: 'One-Hot All', label: 'E1 — One-Hot All (12 feat)', hint: 'Binary 0/1 columns for Sex, Embarked & Pclass' },
  { id: 'E2', short: 'Label', label: 'E2 — Label Encode (7 feat)', hint: 'Single integer per category' },
  { id: 'E3', short: 'Mixed', label: 'E3 — Mixed / Ordinal Pclass (10)', hint: 'Pclass as 1/2/3 + binary Sex & Embarked' },
];

export const SCALING_OPTIONS: Array<{ id: ScalingMethod; short: string; label: string; hint: string }> = [
  { id: 'S1', short: 'Min-Max', label: 'S1 — Min-Max [0, 1]', hint: 'Rescale each feature to [0, 1]' },
  { id: 'S2', short: 'Z-Score', label: 'S2 — Z-Score', hint: 'Zero mean, unit standard deviation' },
  { id: 'S3', short: 'Robust', label: 'S3 — Robust (Median/IQR)', hint: 'Subtract median, divide by IQR' },
  { id: 'S4', short: 'L2 Norm', label: 'S4 — Row L2 Norm', hint: 'Normalize each passenger vector to unit length' },
];

export const FF_ACTIVATIONS: SingleUnitActivation[] = [
  'Step', 'Sigmoid', 'Tanh', 'Linear', 'ReLU', 'Leaky ReLU', 'Softsign',
];

export const MLP_ACTIVATIONS: Array<{ value: MlpActivation; label: string }> = [
  { value: 'relu', label: 'ReLU' },
  { value: 'tanh', label: 'Tanh' },
  { value: 'sigmoid', label: 'Sigmoid' },
  { value: 'leaky_relu', label: 'Leaky ReLU (0.01)' },
];

export const NUM_COLS = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare'] as const;
export const CAT_COLS = ['Sex', 'Embarked'] as const;

export interface BuiltinPreset {
  label: string;
  short: string;
  family: 'knn' | 'neural';
  knn?: KnnConfig;
  neural?: NeuralConfig;
}

export const BUILTIN_PRESETS: Record<string, BuiltinPreset> = {
  best_knn_cv: {
    label: 'best_knn_cv (5-Fold CV Winner)',
    short: 'K=11 · Manhattan · M3_E3_S2',
    family: 'knn',
    knn: { k: 11, metric: 'manhattan', kMethod: 'manual', preproc: { missing: 'M3', encoding: 'E3', scaling: 'S2' } },
  },
  best_knn_val: {
    label: 'best_knn_val (Val Winner)',
    short: 'K=3 · Manhattan · M3_E3_S2',
    family: 'knn',
    knn: { k: 3, metric: 'manhattan', kMethod: 'manual', preproc: { missing: 'M3', encoding: 'E3', scaling: 'S2' } },
  },
  best_mlp_3hidden: {
    label: 'best_mlp_3hidden (3-Hidden MLP)',
    short: 'ReLU · LR=0.5 · EP=300 · M1_E3_S3',
    family: 'neural',
    neural: { variant: 'mlp3', hiddenNeurons: 3, mlpActivation: 'relu', singleActivation: 'Leaky ReLU', lr: 0.5, epochs: 300, threshold: 0.5, seed: 42, preproc: { missing: 'M1', encoding: 'E3', scaling: 'S3' } },
  },
  best_feedforward: {
    label: 'best_feedforward (0-Hidden FF)',
    short: 'Leaky ReLU · LR=0.1 · EP=100 · M1_E3_S3',
    family: 'neural',
    neural: { variant: 'single', hiddenNeurons: 3, mlpActivation: 'relu', singleActivation: 'Leaky ReLU', lr: 0.1, epochs: 100, threshold: 0.5, seed: 42, preproc: { missing: 'M1', encoding: 'E3', scaling: 'S3' } },
  },
  baseline_sigmoid_ff: {
    label: 'baseline_sigmoid_ff (0-Hidden Sigmoid)',
    short: 'Sigmoid · BCE · LR=0.1 · EP=100 · thr=0.4',
    family: 'neural',
    neural: { variant: 'single', hiddenNeurons: 3, mlpActivation: 'relu', singleActivation: 'Sigmoid', lr: 0.1, epochs: 100, threshold: 0.4, seed: 42, preproc: { missing: 'M1', encoding: 'E3', scaling: 'S3' } },
  },
};

export function preprocIdOf(p: PreprocConfig): string {
  return `${p.missing}_${p.encoding}_${p.scaling}`;
}

type RawRecord = Partial<Omit<TitanicRow, 'Sex' | 'Embarked'>> & { Sex?: string | null; Embarked?: string | null };

function isValidNum(x: unknown): x is number {
  return typeof x === 'number' && Number.isFinite(x);
}

function mean(arr: number[]): number {
  return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;
}

function percentile(sorted: number[], q: number): number {
  if (!sorted.length) return 0;
  const pos = (sorted.length - 1) * (q / 100);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function median(arr: number[]): number {
  if (!arr.length) return 0;
  return percentile([...arr].sort((a, b) => a - b), 50);
}

function modeStr(arr: string[]): string {
  const counts = new Map<string, number>();
  for (const v of arr) counts.set(v, (counts.get(v) || 0) + 1);
  let best = 'S';
  let bestC = -1;
  for (const [k, c] of counts.entries()) {
    if (c > bestC || (c === bestC && k < best)) {
      best = k;
      bestC = c;
    }
  }
  return best;
}

function isRowComplete(r: RawRecord): boolean {
  return NUM_COLS.every((c) => isValidNum(r[c])) && CAT_COLS.every((c) => typeof r[c] === 'string' && (r[c] as string).length > 0);
}

export function fitMissing(rows: TitanicRow[], method: MissingMethod): { params: PreprocParams['missing_value']; rows: Record<string, any>[] } {
  if (method === 'M3') {
    const kept = rows.filter(isRowComplete).map((r) => ({ ...r }));
    return { params: { method: 'M3' }, rows: kept };
  }
  const num_fill: Record<string, number> = {};
  for (const c of NUM_COLS) {
    const vals = rows.map((r) => r[c]).filter(isValidNum);
    num_fill[c] = method === 'M1' ? mean(vals) : median(vals);
  }
  const cat_fill: Record<string, string> = {};
  for (const c of CAT_COLS) {
    const vals = rows.map((r) => r[c]).filter((v): v is string => typeof v === 'string' && v.length > 0);
    cat_fill[c] = modeStr(vals);
  }
  const params: PreprocParams['missing_value'] = { method, num_fill, cat_fill };
  return { params, rows: applyMissing(rows, params) };
}

export function applyMissing(rows: RawRecord[], params: PreprocParams['missing_value']): Record<string, any>[] {
  const nf = params?.num_fill || { Pclass: 2.32, Age: 30.05, SibSp: 0.46, Parch: 0.38, Fare: 30.87 };
  const cf = params?.cat_fill || { Sex: 'male', Embarked: 'S' };
  return rows.map((r) => ({
    Pclass: isValidNum(r.Pclass) ? r.Pclass : nf.Pclass,
    Age: isValidNum(r.Age) ? r.Age : nf.Age,
    SibSp: isValidNum(r.SibSp) ? r.SibSp : nf.SibSp,
    Parch: isValidNum(r.Parch) ? r.Parch : nf.Parch,
    Fare: isValidNum(r.Fare) ? r.Fare : nf.Fare,
    Sex: r.Sex && r.Sex.length > 0 ? r.Sex : cf.Sex,
    Embarked: r.Embarked && r.Embarked.length > 0 ? r.Embarked : cf.Embarked,
    Survived: 'Survived' in r ? r.Survived : undefined,
  }));
}

export function fitEncode(rows: Record<string, any>[], method: EncodingMethod): { params: PreprocParams['encoding']; X: number[][] } {
  if (method === 'E1' || method === 'E3') {
    const catCols = method === 'E1' ? ['Sex', 'Embarked', 'Pclass'] : ['Sex', 'Embarked'];
    const numCols = method === 'E1' ? ['Age', 'SibSp', 'Parch', 'Fare'] : ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare'];
    const categories: Record<string, (string | number)[]> = {};
    const feature_names = [...numCols];
    for (const c of catCols) {
      const vals = Array.from(new Set(rows.map((r) => r[c]))).sort((a, b) => String(a).localeCompare(String(b)));
      categories[c] = vals;
      for (const v of vals) feature_names.push(`${c}_${v}`);
    }
    const params: PreprocParams['encoding'] = { method, categories, feature_names };
    return { params, X: applyEncode(rows, params) };
  }
  const catCols = ['Sex', 'Embarked', 'Pclass'];
  const label_mappings: Record<string, Record<string, number>> = {};
  for (const c of catCols) {
    const vals = Array.from(new Set(rows.map((r) => String(r[c])))).sort();
    const map: Record<string, number> = {};
    vals.forEach((v, i) => { map[v] = i; });
    label_mappings[c] = map;
  }
  const params: PreprocParams['encoding'] = {
    method: 'E2',
    label_mappings,
    feature_names: ['Age', 'SibSp', 'Parch', 'Fare', 'Sex_label', 'Embarked_label', 'Pclass_label'],
  };
  return { params, X: applyEncode(rows, params) };
}

export function applyEncode(rows: Record<string, any>[], params: PreprocParams['encoding']): number[][] {
  if (params.method === 'E1' || params.method === 'E3') {
    const catCols = params.method === 'E1' ? ['Sex', 'Embarked', 'Pclass'] : ['Sex', 'Embarked'];
    const numCols = params.method === 'E1' ? ['Age', 'SibSp', 'Parch', 'Fare'] : ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare'];
    const cats = params.categories || {};
    return rows.map((r) => {
      const vec = numCols.map((c) => Number(r[c]));
      for (const c of catCols) {
        const vals = cats[c] || [];
        for (const v of vals) vec.push(String(r[c]) === String(v) ? 1 : 0);
      }
      return vec;
    });
  }
  const lm = params.label_mappings || {};
  return rows.map((r) => [
    Number(r.Age), Number(r.SibSp), Number(r.Parch), Number(r.Fare),
    lm.Sex?.[String(r.Sex)] ?? -1,
    lm.Embarked?.[String(r.Embarked)] ?? -1,
    lm.Pclass?.[String(r.Pclass)] ?? -1,
  ]);
}

export function fitScale(X: number[][], method: ScalingMethod): { params: PreprocParams['scaling']; X: number[][] } {
  const n = X.length;
  const d = X[0].length;
  if (method === 'S1') {
    const min = new Array<number>(d).fill(Infinity);
    const max = new Array<number>(d).fill(-Infinity);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) {
        if (X[i][j] < min[j]) min[j] = X[i][j];
        if (X[i][j] > max[j]) max[j] = X[i][j];
      }
    }
    const scale = min.map((v, j) => (max[j] - v === 0 ? 1 : max[j] - v));
    const params: PreprocParams['scaling'] = { method: 'S1', min, max, scale };
    return { params, X: applyScale(X, params) };
  }
  if (method === 'S2') {
    const mu = new Array<number>(d).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mu[j] += X[i][j];
    for (let j = 0; j < d; j++) mu[j] /= n;
    const v = new Array<number>(d).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) {
        const diff = X[i][j] - mu[j];
        v[j] += diff * diff;
      }
    }
    const std = v.map((x) => Math.sqrt(x / n));
    const scale = std.map((x) => (x === 0 ? 1 : x));
    const params: PreprocParams['scaling'] = { method: 'S2', mean: mu, std, scale };
    return { params, X: applyScale(X, params) };
  }
  if (method === 'S3') {
    const med = new Array<number>(d).fill(0);
    const q25 = new Array<number>(d).fill(0);
    const q75 = new Array<number>(d).fill(0);
    const iqr = new Array<number>(d).fill(0);
    const scale = new Array<number>(d).fill(1);
    for (let j = 0; j < d; j++) {
      const col = X.map((row) => row[j]).sort((a, b) => a - b);
      med[j] = percentile(col, 50);
      q25[j] = percentile(col, 25);
      q75[j] = percentile(col, 75);
      iqr[j] = q75[j] - q25[j];
      scale[j] = iqr[j] === 0 ? 1 : iqr[j];
    }
    const params: PreprocParams['scaling'] = { method: 'S3', median: med, q25, q75, iqr, scale };
    return { params, X: applyScale(X, params) };
  }
  const params: PreprocParams['scaling'] = { method: 'S4', norm: 'l2_rowwise' };
  return { params, X: applyScale(X, params) };
}

export function applyScale(X: number[][], params: PreprocParams['scaling']): number[][] {
  const m = params.method;
  if (m === 'S1' && params.min && params.scale) return X.map((r) => r.map((v, j) => (v - params.min![j]) / params.scale![j]));
  if (m === 'S2' && params.mean && params.scale) return X.map((r) => r.map((v, j) => (v - params.mean![j]) / params.scale![j]));
  if (m === 'S3' && params.median && params.scale) return X.map((r) => r.map((v, j) => (v - params.median![j]) / params.scale![j]));
  return X.map((r) => {
    let s = 0;
    for (let j = 0; j < r.length; j++) s += r[j] * r[j];
    const norm = Math.sqrt(s);
    return norm === 0 ? r.map(() => 0) : r.map((v) => v / norm);
  });
}

export function transformRows(rows: RawRecord[], preproc: PreprocParams): number[][] {
  const m = applyMissing(rows, preproc.missing_value);
  const e = applyEncode(m, preproc.encoding);
  return applyScale(e, preproc.scaling);
}

export function fitTransformSplit(trainRows: TitanicRow[], valRows: TitanicRow[], testRows: TitanicRow[], spec: PreprocConfig) {
  const m = fitMissing(trainRows, spec.missing);
  const valM = applyMissing(valRows, m.params);
  const testM = applyMissing(testRows, m.params);
  const e = fitEncode(m.rows, spec.encoding);
  const valE = applyEncode(valM, e.params);
  const testE = applyEncode(testM, e.params);
  const s = fitScale(e.X, spec.scaling);
  const valS = applyScale(valE, s.params);
  const testS = applyScale(testE, s.params);
  const preproc: PreprocParams = {
    missing_value: m.params,
    encoding: e.params,
    scaling: s.params,
    feature_names: e.params.feature_names,
  };
  return {
    Xtrain: s.X,
    yTrain: m.rows.map((r) => Number(r.Survived)),
    Xval: valS,
    yVal: valRows.map((r) => r.Survived),
    Xtest: testS,
    yTest: testRows.map((r) => r.Survived),
    preproc,
  };
}

export function getSplits(dataset: DatasetPayload) {
  const map = new Map<number, TitanicRow>();
  for (const r of dataset.rows) map.set(r.PassengerId, r);
  const pick = (ids: number[]) => ids.map((id) => map.get(id)).filter((r): r is TitanicRow => Boolean(r)).sort((a, b) => a.PassengerId - b.PassengerId);
  return {
    trainRows: pick(dataset.splits.train_ids),
    valRows: pick(dataset.splits.val_complete_ids),
    testRows: pick(dataset.splits.test_complete_ids),
  };
}

export function computeRocAuc(yTrue: number[], scores: number[]): number {
  let nPos = 0, nNeg = 0;
  for (const y of yTrue) y === 1 ? nPos++ : nNeg++;
  if (nPos === 0 || nNeg === 0) return 0.5;
  const order = scores.map((_, i) => i).sort((a, b) => (scores[a] !== scores[b] ? scores[a] - scores[b] : a - b));
  const ranks = new Array<number>(scores.length);
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && scores[order[j + 1]] === scores[order[i]]) j++;
    const rank = 0.5 * (i + j) + 1;
    for (let k = i; k <= j; k++) ranks[order[k]] = rank;
    i = j + 1;
  }
  let rankSum = 0;
  for (let k = 0; k < yTrue.length; k++) if (yTrue[k] === 1) rankSum += ranks[k];
  return (rankSum - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

export function computeRocCurve(yTrue: number[], scores: (number | null)[]): Array<{ fpr: number; tpr: number }> {
  if (!scores || !scores.every((s): s is number => s !== null && Number.isFinite(s))) return [];
  const nPos = yTrue.filter((y) => y === 1).length;
  const nNeg = yTrue.length - nPos;
  if (nPos === 0 || nNeg === 0) return [{ fpr: 0, tpr: 0 }, { fpr: 1, tpr: 1 }];
  const uniq = Array.from(new Set(scores)).sort((a, b) => b - a);
  const pts: Array<{ fpr: number; tpr: number }> = [{ fpr: 0, tpr: 0 }];
  for (const thr of uniq) {
    let tp = 0, fp = 0;
    for (let i = 0; i < yTrue.length; i++) {
      if (scores[i] >= thr) {
        if (yTrue[i] === 1) tp++;
        else fp++;
      }
    }
    pts.push({ fpr: Number((fp / nNeg).toFixed(4)), tpr: Number((tp / nPos).toFixed(4)) });
  }
  pts.push({ fpr: 1, tpr: 1 });
  return pts;
}

function safeDiv(a: number, b: number): number { return b > 0 ? a / b : 0; }

export function computeMetrics(yTrue: number[], yPred: number[], scores: (number | null)[] | null = null): Metrics {
  let tp = 0, tn = 0, fp = 0, fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === 1 && yPred[i] === 1) tp++;
    else if (yTrue[i] === 0 && yPred[i] === 0) tn++;
    else if (yTrue[i] === 0 && yPred[i] === 1) fp++;
    else fn++;
  }
  const n = yTrue.length;
  const accuracy = safeDiv(tp + tn, n);
  const p1 = safeDiv(tp, tp + fp);
  const r1 = safeDiv(tp, tp + fn);
  const f1_1 = safeDiv(2 * p1 * r1, p1 + r1);
  const p0 = safeDiv(tn, tn + fn);
  const r0 = safeDiv(tn, tn + fp);
  const f1_0 = safeDiv(2 * p0 * r0, p0 + r0);
  const validScores = scores && scores.every((v): v is number => v !== null && Number.isFinite(v));
  return {
    accuracy,
    precision_c1: p1,
    recall_c1: r1,
    f1_c1: f1_1,
    precision_c0: p0,
    recall_c0: r0,
    f1_c0: f1_0,
    macro_precision: 0.5 * (p0 + p1),
    macro_recall: 0.5 * (r0 + r1),
    macro_f1: 0.5 * (f1_0 + f1_1),
    roc_auc: validScores ? computeRocAuc(yTrue, scores) : null,
    tp, tn, fp, fn,
    n_samples: n,
    confusion_matrix: [[tn, fp], [fn, tp]],
  };
}

function makeRng(seed: number) {
  let a = (seed >>> 0) || 42;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare: number | null = null;
  return {
    next,
    nextNormal(mu = 0, std = 1) {
      if (spare !== null) {
        const s = spare;
        spare = null;
        return mu + std * s;
      }
      let u = 0, v = 0;
      while (u === 0) u = next();
      while (v === 0) v = next();
      const mag = Math.sqrt(-2.0 * Math.log(u));
      spare = mag * Math.sin(2.0 * Math.PI * v);
      return mu + std * mag * Math.cos(2.0 * Math.PI * v);
    },
  };
}

function distance(a: number[], b: number[], metric: KnnMetric): number {
  let s = 0;
  if (metric === 'euclidean') {
    for (let i = 0; i < a.length; i++) {
      const d = a[i] - b[i];
      s += d * d;
    }
    return Math.sqrt(Math.max(0, s));
  }
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s;
}

function knnSortedLabels(x: number[], Xtrain: number[][], yTrain: number[], metric: KnnMetric): number[] {
  const idx = Xtrain.map((_, i) => i);
  const dists = Xtrain.map((row) => distance(x, row, metric));
  idx.sort((a, b) => (dists[a] !== dists[b] ? dists[a] - dists[b] : a - b));
  return idx.map((i) => yTrain[i]);
}

function knnVote(sortedLabels: number[], k: number): { pred: number; prob: number } {
  const kk = Math.min(k, sortedLabels.length);
  let ones = 0;
  for (let i = 0; i < kk; i++) if (sortedLabels[i] === 1) ones++;
  const zeros = kk - ones;
  return { pred: ones > zeros ? 1 : zeros > ones ? 0 : sortedLabels[0], prob: ones / kk };
}

function stratifiedKFold(rows: TitanicRow[], nFolds = 5, seed = 42) {
  const rng = makeRng(seed);
  const pos = rows.filter((r) => r.Survived === 1);
  const neg = rows.filter((r) => r.Survived === 0);
  const shuffle = (arr: TitanicRow[]) => {
    const out = [...arr];
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(rng.next() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  };
  const sp = shuffle(pos), sn = shuffle(neg);
  const folds: TitanicRow[][] = Array.from({ length: nFolds }, () => []);
  sp.forEach((r, i) => folds[i % nFolds].push(r));
  sn.forEach((r, i) => folds[i % nFolds].push(r));
  return folds.map((f, i) => ({
    val: f.sort((a, b) => a.PassengerId - b.PassengerId),
    train: folds.flatMap((g, j) => (j === i ? [] : g)).sort((a, b) => a.PassengerId - b.PassengerId),
  }));
}

export function trainKnn(dataset: DatasetPayload, cfg: KnnConfig): RunResult {
  const t0 = performance.now();
  const { trainRows, valRows, testRows } = getSplits(dataset);
  const { Xtrain, yTrain, Xval, yVal, Xtest, yTest, preproc } = fitTransformSplit(trainRows, valRows, testRows, cfg.preproc);
  const kMethod = cfg.kMethod || 'manual';
  const ks = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25].filter((k) => k <= Xtrain.length);
  const searchKs = ks.filter((k) => k <= 19);

  const valSorted = Xval.map((x) => knnSortedLabels(x, Xtrain, yTrain, cfg.metric));
  const testSorted = Xtest.map((x) => knnSortedLabels(x, Xtrain, yTrain, cfg.metric));

  const cvMap = new Map<number, { cvF1: number; cvAcc: number }>();
  if (kMethod === 'cv5') {
    const src = cfg.preproc.missing === 'M3' ? trainRows.filter(isRowComplete) : trainRows;
    const folds = stratifiedKFold(src, 5, 42).map((fold) => {
      const m = fitMissing(fold.train, cfg.preproc.missing);
      const vM = applyMissing(fold.val, m.params);
      const e = fitEncode(m.rows, cfg.preproc.encoding);
      const vE = applyEncode(vM, e.params);
      const s = fitScale(e.X, cfg.preproc.scaling);
      const vS = applyScale(vE, s.params);
      const fy = m.rows.map((r) => Number(r.Survived));
      const vy = vM.map((r) => Number(r.Survived));
      return { sorted: vS.map((x) => knnSortedLabels(x, s.X, fy, cfg.metric)), yVal: vy, maxK: s.X.length };
    });
    for (const k of searchKs) {
      let sumF1 = 0, sumAcc = 0, cnt = 0;
      for (const f of folds) {
        if (k > f.maxK) continue;
        const votes = f.sorted.map((sl) => knnVote(sl, k));
        const m = computeMetrics(f.yVal, votes.map((v) => v.pred), votes.map((v) => v.prob));
        sumF1 += m.f1_c1;
        sumAcc += m.accuracy;
        cnt++;
      }
      if (cnt > 0) cvMap.set(k, { cvF1: sumF1 / cnt, cvAcc: sumAcc / cnt });
    }
  }

  const kCurve = ks.map((k) => {
    const votes = valSorted.map((sl) => knnVote(sl, k));
    const m = computeMetrics(yVal, votes.map((v) => v.pred), votes.map((v) => v.prob));
    const cv = cvMap.get(k);
    return { k, valF1: m.f1_c1, valAcc: m.accuracy, valAuc: m.roc_auc, cvF1: cv?.cvF1, cvAcc: cv?.cvAcc };
  });

  let selectedK = cfg.k;
  if (kMethod === 'val' && searchKs.length > 0) {
    selectedK = kCurve.filter((c) => c.k <= 19).reduce((a, b) =>
      b.valF1 > a.valF1 + 1e-12 || (Math.abs(b.valF1 - a.valF1) <= 1e-12 && b.valAcc > a.valAcc) ? b : a
    ).k;
  } else if (kMethod === 'cv5' && cvMap.size > 0) {
    selectedK = kCurve.filter((c) => c.cvF1 !== undefined).reduce((a, b) =>
      (b.cvF1 ?? -1) > (a.cvF1 ?? -1) + 1e-12 ||
      (Math.abs((b.cvF1 ?? -1) - (a.cvF1 ?? -1)) <= 1e-12 && (b.cvAcc ?? -1) > (a.cvAcc ?? -1)) ? b : a
    ).k;
  }

  const valVotes = valSorted.map((sl) => knnVote(sl, selectedK));
  const testVotes = testSorted.map((sl) => knnVote(sl, selectedK));
  const valPreds = valVotes.map((v) => v.pred);
  const valScores = valVotes.map((v) => v.prob);
  const testPreds = testVotes.map((v) => v.pred);
  const testScores = testVotes.map((v) => v.prob);
  const pId = preprocIdOf(cfg.preproc);
  const modeTxt = kMethod === 'cv5' ? 'Auto 5-Fold CV' : kMethod === 'val' ? 'Auto Val' : 'Manual K';

  const exportPayload: SavedModelEntry = {
    key: `knn_${cfg.metric}_K${selectedK}_${pId}`,
    config: {
      tag: `live_knn_${pId}`,
      config_id: `KNN_${cfg.metric}_K${String(selectedK).padStart(2, '0')}`,
      preprocessing_id: pId,
      distance: cfg.metric,
      k: selectedK,
      tie_breaking: 'nearest_neighbor',
      n_train: Xtrain.length,
      n_val: Xval.length,
      n_test: Xtest.length,
    },
    preprocessing: preproc,
    weights: {
      X_train: Xtrain,
      y_train: yTrain,
      k: [selectedK],
      metric: [cfg.metric],
    },
  };

  return {
    id: `live_knn_${kMethod}_${cfg.metric}_K${selectedK}_${pId}`,
    label: `KNN (K=${selectedK}, ${cfg.metric === 'manhattan' ? 'Manhattan' : 'Euclidean'})`,
    subtitle: `Live · ${modeTxt} · ${pId} · ${preproc.feature_names.length} feat`,
    family: 'knn',
    mode: 'live',
    preprocId: pId,
    featureNames: preproc.feature_names,
    paramCount: Xtrain.length * preproc.feature_names.length,
    complexityLabel: `${Xtrain.length} refs × ${preproc.feature_names.length} feat`,
    nTrainUsed: Xtrain.length,
    nValUsed: Xval.length,
    nTestUsed: Xtest.length,
    trainTimeMs: performance.now() - t0,
    valMetrics: computeMetrics(yVal, valPreds, valScores),
    testMetrics: computeMetrics(yTest, testPreds, testScores),
    valPreds, valScores, testPreds, testScores,
    valY: yVal, testY: yTest,
    supportsScore: true,
    kCurve,
    selectedK,
    kMethodUsed: kMethod,
    exportPayload,
    predictOne(passenger: PassengerInput) {
      const [x] = transformRows([passenger], preproc);
      const sl = knnSortedLabels(x, Xtrain, yTrain, cfg.metric);
      const v = knnVote(sl, selectedK);
      return { pred: v.pred, score: v.prob, isProb: true };
    },
  };
}

function sigmoid(z: number): number {
  const c = Math.max(-500, Math.min(500, z));
  return 1 / (1 + Math.exp(-c));
}

function ffActivate(z: number, act: SingleUnitActivation): number {
  switch (act) {
    case 'Step': return z >= 0 ? 1 : 0;
    case 'Sigmoid': return sigmoid(z);
    case 'Tanh': return Math.tanh(z);
    case 'Linear': return z;
    case 'ReLU': return Math.max(0, z);
    case 'Leaky ReLU': return z >= 0 ? z : 0.01 * z;
    default: return z / (1 + Math.abs(z));
  }
}

function ffPred(z: number, a: number, act: SingleUnitActivation, threshold: number): number {
  if (act === 'ReLU') return a > 0 ? 1 : 0;
  if (act === 'Sigmoid') return a >= threshold ? 1 : 0;
  if (act === 'Step') return z >= 0 ? 1 : 0;
  return a >= 0 ? 1 : 0;
}

export function trainNeural(dataset: DatasetPayload, cfg: NeuralConfig): RunResult {
  const t0 = performance.now();
  const { trainRows, valRows, testRows } = getSplits(dataset);
  const { Xtrain, yTrain, Xval, yVal, Xtest, yTest, preproc } = fitTransformSplit(trainRows, valRows, testRows, cfg.preproc);
  const n = Xtrain.length;
  const d = Xtrain[0].length;
  const rng = makeRng(cfg.seed ?? 42);
  const pId = preprocIdOf(cfg.preproc);

  if (cfg.variant === 'single') {
    const act = cfg.singleActivation;
    const w = Array.from({ length: d }, () => rng.nextNormal(0, 0.01));
    let b = 0;
    const lossHistory: number[] = [];
    let diverged = false;
    let divergeReason: string | null = null;
    const ySigned = yTrain.map((y) => 2 * y - 1);

    for (let ep = 1; ep <= cfg.epochs; ep++) {
      let loss = 0;
      const gw = new Array<number>(d).fill(0);
      let gb = 0;
      for (let i = 0; i < n; i++) {
        let z = b;
        const x = Xtrain[i];
        for (let j = 0; j < d; j++) z += x[j] * w[j];
        const a = ffActivate(z, act);
        if (!Number.isFinite(z) || !Number.isFinite(a)) {
          diverged = true; divergeReason = `Non-finite activation at epoch ${ep}`; break;
        }
        let dz = 0;
        if (act === 'Step') {
          if (yTrain[i] !== a) loss += 1;
          dz = -(yTrain[i] - a) / n;
        } else if (act === 'Sigmoid') {
          const ac = Math.max(1e-12, Math.min(1 - 1e-12, a));
          loss += -(yTrain[i] * Math.log(ac) + (1 - yTrain[i]) * Math.log(1 - ac));
          dz = (a - yTrain[i]) / n;
        } else if (act === 'Tanh') {
          const err = a - ySigned[i];
          loss += err * err;
          dz = (2 / n) * err * (1 - a * a);
        } else if (act === 'Linear') {
          const err = a - ySigned[i];
          loss += err * err;
          dz = (2 / n) * err;
        } else if (act === 'ReLU') {
          const err = a - yTrain[i];
          loss += err * err;
          dz = (2 / n) * err * (z > 0 ? 1 : 0);
        } else if (act === 'Leaky ReLU') {
          const err = a - ySigned[i];
          loss += err * err;
          dz = (2 / n) * err * (z >= 0 ? 1 : 0.01);
        } else {
          const err = a - ySigned[i];
          loss += err * err;
          const denom = 1 + Math.abs(z);
          dz = (2 / n) * err * (1 / (denom * denom));
        }
        gb += dz;
        for (let j = 0; j < d; j++) gw[j] += x[j] * dz;
      }
      if (diverged) break;
      loss /= n;
      if (!Number.isFinite(loss) || loss > 1e8 || gw.some((g) => !Number.isFinite(g))) {
        diverged = true; divergeReason = `Overflow/divergence at epoch ${ep}`; break;
      }
      lossHistory.push(loss);
      for (let j = 0; j < d; j++) w[j] -= cfg.lr * gw[j];
      b -= cfg.lr * gb;
      const wnorm = Math.sqrt(w.reduce((s, v) => s + v * v, 0));
      if (!Number.isFinite(b) || !Number.isFinite(wnorm) || wnorm > 1e8) {
        diverged = true; divergeReason = `Weight explosion at epoch ${ep}`; break;
      }
    }

    const supportsScore = act !== 'Step' && !diverged;
    const evalX = (X: number[][]) => {
      const preds: number[] = [], scores: (number | null)[] = [];
      for (const x of X) {
        let z = b;
        for (let j = 0; j < d; j++) z += x[j] * w[j];
        const a = ffActivate(z, act);
        preds.push(diverged || !Number.isFinite(a) ? 0 : ffPred(z, a, act, cfg.threshold));
        scores.push(diverged || !supportsScore || !Number.isFinite(a) ? null : a);
      }
      return { preds, scores };
    };
    const valRes = evalX(Xval);
    const testRes = evalX(Xtest);
    const lossLabel = act === 'Sigmoid' ? 'Training BCE Loss' : act === 'Step' ? '0-1 Mistake Rate' : act === 'ReLU' ? 'MSE on {0, 1}' : 'MSE on {-1, +1}';

    const exportPayload: SavedModelEntry = {
      key: `ff_${act.toLowerCase().replace(/\s+/g, '_')}_LR${cfg.lr}_EP${cfg.epochs}_${pId}`,
      config: {
        tag: `live_ff_${pId}`,
        config_id: `FF_${act.toLowerCase().replace(/\s+/g, '_')}_LR${cfg.lr}_EP${cfg.epochs}`,
        preprocessing_id: pId,
        activation: act,
        lr: cfg.lr,
        epochs: cfg.epochs,
        threshold: cfg.threshold,
        n_train: n,
        n_val: Xval.length,
        n_test: Xtest.length,
      },
      preprocessing: preproc,
      weights: {
        weights: w,
        bias: [b],
        loss_history: lossHistory,
        activation: [act],
        lr: [cfg.lr],
        epochs: [cfg.epochs],
        threshold: [cfg.threshold],
      },
    };

    return {
      id: `live_ff_${act}_LR${cfg.lr}_EP${cfg.epochs}_${pId}`,
      label: `Single-Layer FF (${act})`,
      subtitle: `Live · 0 hidden · LR=${cfg.lr} · EP=${cfg.epochs} · ${pId}`,
      family: 'neural',
      mode: 'live',
      preprocId: pId,
      featureNames: preproc.feature_names,
      paramCount: d + 1,
      complexityLabel: `${d + 1} params (0-hid)`,
      nTrainUsed: n,
      nValUsed: Xval.length,
      nTestUsed: Xtest.length,
      trainTimeMs: performance.now() - t0,
      valMetrics: computeMetrics(yVal, valRes.preds, supportsScore ? valRes.scores : null),
      testMetrics: computeMetrics(yTest, testRes.preds, supportsScore ? testRes.scores : null),
      valPreds: valRes.preds, valScores: valRes.scores,
      testPreds: testRes.preds, testScores: testRes.scores,
      valY: yVal, testY: yTest,
      lossHistory, lossLabel, diverged, divergeReason, supportsScore,
      exportPayload,
      predictOne(passenger: PassengerInput) {
        const [x] = transformRows([passenger], preproc);
        let z = b;
        for (let j = 0; j < d; j++) z += x[j] * w[j];
        const a = ffActivate(z, act);
        return { pred: ffPred(z, a, act, cfg.threshold), score: supportsScore ? a : null, isProb: act === 'Sigmoid' };
      },
    };
  }

  const h = cfg.hiddenNeurons || 3;
  const act: MlpActivation = cfg.mlpActivation || 'relu';
  const s1 = Math.sqrt(act === 'relu' || act === 'leaky_relu' ? 2 / d : 1 / d);
  const s2 = Math.sqrt(1 / h);
  const W1 = Array.from({ length: d }, () => Array.from({ length: h }, () => rng.nextNormal(0, s1)));
  const b1 = new Array<number>(h).fill(0);
  const W2 = Array.from({ length: h }, () => rng.nextNormal(0, s2));
  let b2 = 0;

  const hAct = (z: number) => (act === 'tanh' ? Math.tanh(z) : act === 'sigmoid' ? sigmoid(z) : act === 'relu' ? Math.max(0, z) : z >= 0 ? z : 0.01 * z);
  const hDeriv = (z: number, a: number) => (act === 'tanh' ? 1 - a * a : act === 'sigmoid' ? a * (1 - a) : act === 'relu' ? (z > 0 ? 1 : 0) : z >= 0 ? 1 : 0.01);

  const lossHistory: number[] = [];
  let diverged = false;
  let divergeReason: string | null = null;

  for (let ep = 1; ep <= cfg.epochs; ep++) {
    let loss = 0;
    const gW1 = Array.from({ length: d }, () => new Array<number>(h).fill(0));
    const gb1 = new Array<number>(h).fill(0);
    const gW2 = new Array<number>(h).fill(0);
    let gb2 = 0;
    for (let i = 0; i < n; i++) {
      const x = Xtrain[i];
      const z1 = new Array<number>(h);
      const a1 = new Array<number>(h);
      let z2 = b2;
      for (let k = 0; k < h; k++) {
        let s = b1[k];
        for (let j = 0; j < d; j++) s += x[j] * W1[j][k];
        z1[k] = s;
        a1[k] = hAct(s);
        z2 += a1[k] * W2[k];
      }
      const a2 = sigmoid(z2);
      const ac = Math.max(1e-12, Math.min(1 - 1e-12, a2));
      loss += -(yTrain[i] * Math.log(ac) + (1 - yTrain[i]) * Math.log(1 - ac));
      const dz2 = (a2 - yTrain[i]) / n;
      gb2 += dz2;
      for (let k = 0; k < h; k++) {
        gW2[k] += a1[k] * dz2;
        const dz1 = dz2 * W2[k] * hDeriv(z1[k], a1[k]);
        gb1[k] += dz1;
        for (let j = 0; j < d; j++) gW1[j][k] += x[j] * dz1;
      }
    }
    loss /= n;
    if (!Number.isFinite(loss) || loss > 1e8) {
      diverged = true; divergeReason = `Overflow/divergence at epoch ${ep}`; break;
    }
    lossHistory.push(loss);
    for (let k = 0; k < h; k++) {
      W2[k] -= cfg.lr * gW2[k];
      b1[k] -= cfg.lr * gb1[k];
      for (let j = 0; j < d; j++) W1[j][k] -= cfg.lr * gW1[j][k];
    }
    b2 -= cfg.lr * gb2;
  }

  const forward = (x: number[]) => {
    let z2 = b2;
    for (let k = 0; k < h; k++) {
      let s = b1[k];
      for (let j = 0; j < d; j++) s += x[j] * W1[j][k];
      z2 += hAct(s) * W2[k];
    }
    return sigmoid(z2);
  };

  const valScores = Xval.map(forward);
  const valPreds = valScores.map((p) => (p >= cfg.threshold ? 1 : 0));
  const testScores = Xtest.map(forward);
  const testPreds = testScores.map((p) => (p >= cfg.threshold ? 1 : 0));
  const paramCount = d * h + h + h + 1;

  const exportPayload: SavedModelEntry = {
    key: `mlp${h}_${act}_LR${cfg.lr}_EP${cfg.epochs}_${pId}`,
    config: {
      tag: `live_mlp${h}_${pId}`,
      config_id: `MLP${h}_${act}_LR${cfg.lr}_EP${cfg.epochs}`,
      architecture: `Input(${d}) -> Hidden(${h}, ${act}) -> Output(1, sigmoid)`,
      trainable_params: paramCount,
      preprocessing_id: pId,
      hidden_neurons: h,
      hidden_activation: act,
      lr: cfg.lr,
      epochs: cfg.epochs,
      threshold: cfg.threshold,
      seed: cfg.seed ?? 42,
      n_train: n,
      n_val: Xval.length,
      n_test: Xtest.length,
      final_train_bce_loss: lossHistory.length ? lossHistory[lossHistory.length - 1] : null,
    },
    preprocessing: preproc,
    weights: {
      W1,
      b1,
      W2: W2.map((v) => [v]),
      b2: [b2],
      loss_history: lossHistory,
    },
  };

  return {
    id: `live_mlp${h}_${act}_LR${cfg.lr}_EP${cfg.epochs}_${pId}`,
    label: `MLP (${h} hidden, ${act})`,
    subtitle: `Live · ${paramCount} params · LR=${cfg.lr} · EP=${cfg.epochs} · ${pId}`,
    family: 'neural',
    mode: 'live',
    preprocId: pId,
    featureNames: preproc.feature_names,
    paramCount,
    complexityLabel: `${paramCount} params (${h}-hid)`,
    nTrainUsed: n,
    nValUsed: Xval.length,
    nTestUsed: Xtest.length,
    trainTimeMs: performance.now() - t0,
    valMetrics: computeMetrics(yVal, valPreds, diverged ? null : valScores),
    testMetrics: computeMetrics(yTest, testPreds, diverged ? null : testScores),
    valPreds, valScores, testPreds, testScores,
    valY: yVal, testY: yTest,
    lossHistory, lossLabel: 'Training BCE Loss', diverged, divergeReason, supportsScore: !diverged,
    exportPayload,
    predictOne(passenger: PassengerInput) {
      const [x] = transformRows([passenger], preproc);
      const p = forward(x);
      return { pred: p >= cfg.threshold ? 1 : 0, score: p, isProb: true };
    },
  };
}

export function detectCheckpointType(entry: Partial<SavedModelEntry>): 'knn' | 'mlp' | 'single_ff' | null {
  const w = entry?.weights || {};
  if (Array.isArray(w.X_train) && Array.isArray(w.y_train)) return 'knn';
  if (Array.isArray(w.W1) && Array.isArray(w.b1) && Array.isArray(w.W2)) return 'mlp';
  if (Array.isArray(w.weights) && w.bias !== undefined) return 'single_ff';
  return null;
}

export function evaluateCheckpoint(dataset: DatasetPayload, entry: SavedModelEntry, isImported = false): RunResult {
  const t0 = performance.now();
  const { valRows, testRows } = getSplits(dataset);
  const preproc = entry.preprocessing;
  const Xval = transformRows(valRows, preproc);
  const Xtest = transformRows(testRows, preproc);
  const yVal = valRows.map((r) => r.Survived);
  const yTest = testRows.map((r) => r.Survived);
  const key = entry.key || entry.config?.config_id || 'checkpoint';
  const cfg = entry.config || {};
  const pId = cfg.preprocessing_id || cfg.exp_id || `${preproc.missing_value.method}_${preproc.encoding.method}_${preproc.scaling.method}`;
  const kind = detectCheckpointType(entry);
  const mode: RunResult['mode'] = isImported ? 'imported' : 'saved';

  if (kind === 'knn') {
    const Xtr: number[][] = entry.weights.X_train;
    const ytr: number[] = entry.weights.y_train;
    const k = Number(Array.isArray(entry.weights.k) ? entry.weights.k[0] : (entry.weights.k ?? cfg.k ?? 11));
    const metric = String(Array.isArray(entry.weights.metric) ? entry.weights.metric[0] : (entry.weights.metric ?? cfg.distance ?? 'manhattan')).toLowerCase() as KnnMetric;
    const vv = Xval.map((x) => knnVote(knnSortedLabels(x, Xtr, ytr, metric), k));
    const tv = Xtest.map((x) => knnVote(knnSortedLabels(x, Xtr, ytr, metric), k));
    const vp = vv.map((v) => v.pred), vs = vv.map((v) => v.prob);
    const tp = tv.map((v) => v.pred), ts = tv.map((v) => v.prob);
    const featLen = preproc.feature_names?.length || Xtr[0]?.length || 0;
    return {
      id: key,
      label: isImported
        ? `Imported KNN: ${cfg.config_id || key} (K=${k}, ${metric === 'manhattan' ? 'Manhattan' : 'Euclidean'})`
        : (key === 'best_knn_cv' ? `Saved KNN CV (K=${k}, ${metric === 'manhattan' ? 'Manhattan' : 'Euclidean'})`
          : key === 'best_knn_val' ? `Saved KNN Val (K=${k}, ${metric === 'manhattan' ? 'Manhattan' : 'Euclidean'})`
          : `Saved KNN: ${key} (K=${k})`),
      subtitle: `${isImported ? 'Imported checkpoint' : 'Saved checkpoint'} · ${pId} · ${Xtr.length} train pts`,
      family: 'knn', mode, preprocId: pId,
      featureNames: preproc.feature_names || [],
      paramCount: Xtr.length * featLen,
      complexityLabel: `${Xtr.length} refs × ${featLen} feat`,
      nTrainUsed: Xtr.length, nValUsed: Xval.length, nTestUsed: Xtest.length,
      trainTimeMs: performance.now() - t0,
      valMetrics: computeMetrics(yVal, vp, vs),
      testMetrics: computeMetrics(yTest, tp, ts),
      valPreds: vp, valScores: vs, testPreds: tp, testScores: ts,
      valY: yVal, testY: yTest,
      supportsScore: true,
      exportPayload: entry,
      predictOne(passenger: PassengerInput) {
        const [x] = transformRows([passenger], preproc);
        const v = knnVote(knnSortedLabels(x, Xtr, ytr, metric), k);
        return { pred: v.pred, score: v.prob, isProb: true };
      },
    };
  }

  if (kind === 'mlp') {
    const W1: number[][] = entry.weights.W1;
    const b1: number[] = entry.weights.b1;
    const W2: (number | number[])[] = entry.weights.W2;
    const b2 = Number(Array.isArray(entry.weights.b2) ? entry.weights.b2[0] : (entry.weights.b2 ?? 0));
    const act = String(cfg.hidden_activation || entry.weights.activation?.[0] || 'relu').toLowerCase();
    const thr = Number(cfg.threshold ?? entry.weights.threshold?.[0] ?? 0.5);
    const hAct = (z: number) => (act === 'tanh' ? Math.tanh(z) : act === 'sigmoid' ? sigmoid(z) : act === 'relu' ? Math.max(0, z) : z >= 0 ? z : 0.01 * z);
    const forward = (x: number[]) => {
      let z2 = b2;
      for (let k = 0; k < b1.length; k++) {
        let s = b1[k];
        for (let j = 0; j < x.length; j++) s += x[j] * W1[j][k];
        const w2Row = W2[k];
        const w2v = Array.isArray(w2Row) ? w2Row[0] : w2Row;
        z2 += hAct(s) * w2v;
      }
      return sigmoid(z2);
    };
    const vs = Xval.map(forward), vp = vs.map((p) => (p >= thr ? 1 : 0));
    const ts = Xtest.map(forward), tp = ts.map((p) => (p >= thr ? 1 : 0));
    const lossHistory: number[] = entry.weights.loss_history || [];
    const paramCount = cfg.trainable_params || (W1.length * b1.length + b1.length + b1.length + 1);
    return {
      id: key,
      label: isImported
        ? `Imported MLP-${b1.length}: ${cfg.config_id || key}`
        : `Saved MLP-${b1.length} (${act}, LR=${cfg.lr ?? '?'}, EP=${cfg.epochs ?? '?'})`,
      subtitle: `${isImported ? 'Imported checkpoint' : 'Saved checkpoint'} · ${paramCount} params · ${pId}`,
      family: 'neural', mode, preprocId: pId,
      featureNames: preproc.feature_names || [],
      paramCount,
      complexityLabel: `${paramCount} params (${b1.length}-hid)`,
      nTrainUsed: cfg.n_train || 623, nValUsed: Xval.length, nTestUsed: Xtest.length,
      trainTimeMs: performance.now() - t0,
      valMetrics: computeMetrics(yVal, vp, vs),
      testMetrics: computeMetrics(yTest, tp, ts),
      valPreds: vp, valScores: vs, testPreds: tp, testScores: ts,
      valY: yVal, testY: yTest,
      lossHistory, lossLabel: 'Training BCE Loss',
      supportsScore: true,
      exportPayload: entry,
      predictOne(passenger: PassengerInput) {
        const [x] = transformRows([passenger], preproc);
        const p = forward(x);
        return { pred: p >= thr ? 1 : 0, score: p, isProb: true };
      },
    };
  }

  const w: number[] = entry.weights.weights;
  const b = Number(Array.isArray(entry.weights.bias) ? entry.weights.bias[0] : (entry.weights.bias ?? 0));
  const lossHistory: number[] = entry.weights.loss_history || [];
  const actRaw = key === 'baseline_sigmoid_ff'
    ? 'Sigmoid'
    : (Array.isArray(entry.weights.activation) ? entry.weights.activation[0] : (entry.weights.activation || cfg.activation || 'Sigmoid'));
  const act = String(actRaw) as SingleUnitActivation;
  const thr = key === 'baseline_sigmoid_ff'
    ? Number(cfg.hyperparameters?.threshold ?? 0.4)
    : Number(Array.isArray(entry.weights.threshold) ? entry.weights.threshold[0] : (cfg.threshold ?? 0.5));
  const supportsScore = act !== 'Step';
  const fwd = (x: number[]) => {
    let z = b;
    for (let j = 0; j < w.length; j++) z += x[j] * w[j];
    const a = ffActivate(z, act);
    return { pred: ffPred(z, a, act, thr), out: a };
  };
  const vr = Xval.map(fwd), tr = Xtest.map(fwd);
  const vp = vr.map((r) => r.pred), vs = vr.map((r) => (supportsScore ? r.out : null));
  const tp = tr.map((r) => r.pred), ts = tr.map((r) => (supportsScore ? r.out : null));
  const paramCount = w.length + 1;
  return {
    id: key,
    label: isImported
      ? `Imported FF (${act}): ${cfg.config_id || key}`
      : (key === 'baseline_sigmoid_ff'
        ? `Saved Baseline FF (Sigmoid, thr=${thr})`
        : `Saved Single-Layer FF (${act})`),
    subtitle: `${isImported ? 'Imported checkpoint' : 'Saved checkpoint'} · ${pId} · LR=${cfg.lr ?? cfg.hyperparameters?.lr ?? '?'} · EP=${cfg.epochs ?? cfg.hyperparameters?.epochs ?? '?'}`,
    family: 'neural', mode, preprocId: pId,
    featureNames: preproc.feature_names || [],
    paramCount,
    complexityLabel: `${paramCount} params (0-hid)`,
    nTrainUsed: cfg.n_train || cfg.n_train_used || 623,
    nValUsed: Xval.length, nTestUsed: Xtest.length,
    trainTimeMs: performance.now() - t0,
    valMetrics: computeMetrics(yVal, vp, supportsScore ? vs : null),
    testMetrics: computeMetrics(yTest, tp, supportsScore ? ts : null),
    valPreds: vp, valScores: vs, testPreds: tp, testScores: ts,
    valY: yVal, testY: yTest,
    lossHistory,
    lossLabel: act === 'Sigmoid' ? 'Training BCE Loss' : 'Training MSE Loss',
    supportsScore,
    exportPayload: entry,
    predictOne(passenger: PassengerInput) {
      const [x] = transformRows([passenger], preproc);
      const r = fwd(x);
      return { pred: r.pred, score: supportsScore ? r.out : null, isProb: act === 'Sigmoid' };
    },
  };
}

export interface ImportedModelResult {
  key: string;
  kind: 'knn' | 'mlp' | 'single_ff';
  entry: SavedModelEntry;
  evaluated: RunResult;
}

export function parseImportedModelsJson(
  rawText: string,
  dataset: DatasetPayload
): { ok: true; models: ImportedModelResult[]; warnings: string[] } | { ok: false; error: string } {
  let parsed: any;
  try {
    parsed = JSON.parse(rawText);
  } catch (e: any) {
    return { ok: false, error: `Invalid JSON syntax: ${e.message}` };
  }
  if (!parsed || typeof parsed !== 'object') {
    return { ok: false, error: 'JSON root must be an object.' };
  }

  let candidates: any[] = [];
  if (parsed.models && typeof parsed.models === 'object' && !Array.isArray(parsed.models)) {
    candidates = Object.entries(parsed.models).map(([k, v]: [string, any]) => ({ key: v.key || k, ...v }));
  } else if (Array.isArray(parsed)) {
    candidates = parsed.map((v, i) => ({ key: v?.key || v?.config?.config_id || `imported_${i + 1}`, ...v }));
  } else if (parsed.weights && parsed.preprocessing) {
    candidates = [{ key: parsed.key || parsed.config?.config_id || `imported_${Date.now()}`, ...parsed }];
  } else {
    return {
      ok: false,
      error: 'Unrecognized format. Expected a checkpoint with { preprocessing, weights } or a bundle with { models: { ... } }.',
    };
  }

  const valid: ImportedModelResult[] = [];
  const warnings: string[] = [];
  for (const item of candidates) {
    const kind = detectCheckpointType(item);
    if (!kind) {
      warnings.push(`${item.key || 'unnamed'}: unrecognized model weights schema.`);
      continue;
    }
    if (!item.preprocessing?.missing_value || !item.preprocessing?.encoding || !item.preprocessing?.scaling) {
      warnings.push(`${item.key || 'unnamed'}: missing preprocessing.{missing_value, encoding, scaling}.`);
      continue;
    }
    try {
      const evaluated = evaluateCheckpoint(dataset, item as SavedModelEntry, true);
      valid.push({ key: item.key, kind, entry: item as SavedModelEntry, evaluated });
    } catch (e: any) {
      warnings.push(`${item.key || 'unnamed'}: evaluation failed (${e.message}).`);
    }
  }

  if (valid.length === 0) {
    return { ok: false, error: warnings.join(' | ') || 'No valid model checkpoints found.' };
  }
  return { ok: true, models: valid, warnings };
}

export function downloadJson(filename: string, obj: unknown) {
  const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
