import {
  DatasetPayload,
  EncodingMethod,
  KnnConfig,
  KnnMetric,
  KSelectionMethod,
  Metrics,
  MissingMethod,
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

const NUMERICAL_COLS: Array<'Pclass' | 'Age' | 'SibSp' | 'Parch' | 'Fare'> = [
  'Pclass',
  'Age',
  'SibSp',
  'Parch',
  'Fare',
];
const CATEGORICAL_COLS: Array<'Sex' | 'Embarked'> = ['Sex', 'Embarked'];

export const PREPROC_DESCRIPTIONS: Record<string, string> = {
  M1: 'Mean / Mode imputation',
  M2: 'Median / Mode imputation',
  M3: 'Drop incomplete rows (complete-case)',
  E1: 'One-Hot all (Sex, Embarked, Pclass)',
  E2: 'Label encode (Sex, Embarked, Pclass)',
  E3: 'Mixed (Ordinal Pclass + One-Hot Sex, Embarked)',
  S1: 'Min-Max [0, 1]',
  S2: 'Z-Score standardization',
  S3: 'Robust (Median / IQR)',
  S4: 'Row-wise L2 norm',
};

export function preprocIdOf(p: PreprocConfig): string {
  return `${p.missing}_${p.encoding}_${p.scaling}`;
}

// ---------- Deterministic Seeded RNG (Mulberry32 + Box-Muller) ----------
function createRng(seed: number) {
  let state = seed >>> 0;
  const nextUniform = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare: number | null = null;
  const nextNormal = (mean = 0, std = 1) => {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return mean + std * val;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = nextUniform();
    while (v === 0) v = nextUniform();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const z0 = mag * Math.cos(2.0 * Math.PI * v);
    const z1 = mag * Math.sin(2.0 * Math.PI * v);
    spare = z1;
    return mean + std * z0;
  };
  return { nextNormal };
}

// ---------- Numeric helpers matching NumPy ----------
function mean(vals: number[]): number {
  if (vals.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < vals.length; i++) s += vals[i];
  return s / vals.length;
}

function percentile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const pos = (q / 100) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  const frac = pos - lo;
  return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

function median(vals: number[]): number {
  const s = [...vals].sort((a, b) => a - b);
  return percentile(s, 50);
}

function modeString(vals: string[]): string {
  const counts = new Map<string, number>();
  for (const v of vals) counts.set(v, (counts.get(v) || 0) + 1);
  let best = vals[0] || 'S';
  let bestCount = -1;
  // Tie-break alphabetically like pandas.mode()
  const keys = Array.from(counts.keys()).sort();
  for (const k of keys) {
    const c = counts.get(k)!;
    if (c > bestCount) {
      best = k;
      bestCount = c;
    }
  }
  return best;
}

function isRowComplete(r: TitanicRow): boolean {
  return (
    r.Pclass !== null &&
    r.Age !== null &&
    !Number.isNaN(r.Age) &&
    r.SibSp !== null &&
    r.Parch !== null &&
    r.Fare !== null &&
    !Number.isNaN(r.Fare) &&
    r.Sex !== null &&
    r.Sex !== '' &&
    r.Embarked !== null &&
    r.Embarked !== ''
  );
}

function isFiniteNum(v: number | null | undefined): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

// ---------- Preprocessing (M -> E -> S) ----------
interface ImputedRow {
  Pclass: number;
  Age: number;
  SibSp: number;
  Parch: number;
  Fare: number;
  Sex: string;
  Embarked: string;
  Survived?: number;
}

function applyMissingFit(
  trainRows: TitanicRow[],
  m: MissingMethod
): { params: PreprocParams['missing_value']; rows: ImputedRow[] } {
  if (m === 'M3') {
    const rows = trainRows.filter(isRowComplete).map((r) => ({
      Pclass: r.Pclass,
      Age: r.Age!,
      SibSp: r.SibSp,
      Parch: r.Parch,
      Fare: r.Fare!,
      Sex: r.Sex!,
      Embarked: r.Embarked!,
      Survived: r.Survived,
    }));
    return { params: { method: 'M3' }, rows };
  }

  const numFill: Record<string, number> = {};
  for (const col of NUMERICAL_COLS) {
    const vals = trainRows.map((r) => r[col]).filter(isFiniteNum);
    numFill[col] = m === 'M1' ? mean(vals) : median(vals);
  }
  const catFill: Record<string, string> = {};
  for (const col of CATEGORICAL_COLS) {
    const vals = trainRows
      .map((r) => r[col])
      .filter((v): v is string => typeof v === 'string' && v.length > 0);
    catFill[col] = modeString(vals);
  }

  const params: PreprocParams['missing_value'] = { method: m, num_fill: numFill, cat_fill: catFill };
  const rows = applyMissingTransform(trainRows, params);
  return { params, rows };
}

function applyMissingTransform(
  rows: (TitanicRow | PassengerInput)[],
  params: PreprocParams['missing_value']
): ImputedRow[] {
  const numFill = params.num_fill || { Pclass: 2.32, Age: 30.05, SibSp: 0.46, Parch: 0.38, Fare: 30.87 };
  const catFill = params.cat_fill || { Sex: 'male', Embarked: 'S' };
  return rows.map((r) => ({
    Pclass: isFiniteNum(r.Pclass) ? r.Pclass : numFill.Pclass,
    Age: isFiniteNum(r.Age) ? r.Age : numFill.Age,
    SibSp: isFiniteNum(r.SibSp) ? r.SibSp : numFill.SibSp,
    Parch: isFiniteNum(r.Parch) ? r.Parch : numFill.Parch,
    Fare: isFiniteNum(r.Fare) ? r.Fare : numFill.Fare,
    Sex: r.Sex && r.Sex.length > 0 ? r.Sex : catFill.Sex,
    Embarked: r.Embarked && r.Embarked.length > 0 ? r.Embarked : catFill.Embarked,
    Survived: 'Survived' in r ? r.Survived : undefined,
  }));
}

function applyEncodingFit(
  trainRows: ImputedRow[],
  e: EncodingMethod
): { params: PreprocParams['encoding']; X: number[][] } {
  if (e === 'E1' || e === 'E3') {
    const catCols: Array<'Sex' | 'Embarked' | 'Pclass'> =
      e === 'E1' ? ['Sex', 'Embarked', 'Pclass'] : ['Sex', 'Embarked'];
    const numCols: Array<'Pclass' | 'Age' | 'SibSp' | 'Parch' | 'Fare'> =
      e === 'E1' ? ['Age', 'SibSp', 'Parch', 'Fare'] : ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare'];
    const categories: Record<string, (string | number)[]> = {};
    const featureNames: string[] = [...numCols];
    for (const col of catCols) {
      const uniq = Array.from(new Set(trainRows.map((r) => r[col]))).sort((a, b) =>
        String(a).localeCompare(String(b))
      );
      categories[col] = uniq;
      for (const c of uniq) featureNames.push(`${col}_${c}`);
    }
    const params: PreprocParams['encoding'] = {
      method: e,
      categories,
      feature_names: featureNames,
    };
    return { params, X: applyEncodingTransform(trainRows, params) };
  }

  // E2: label encoding
  const catCols: Array<'Sex' | 'Embarked' | 'Pclass'> = ['Sex', 'Embarked', 'Pclass'];
  const labelMappings: Record<string, Record<string, number>> = {};
  const featureNames = ['Age', 'SibSp', 'Parch', 'Fare', 'Sex_label', 'Embarked_label', 'Pclass_label'];
  for (const col of catCols) {
    const uniq = Array.from(new Set(trainRows.map((r) => String(r[col])))).sort();
    const mp: Record<string, number> = {};
    uniq.forEach((u, idx) => {
      mp[u] = idx;
    });
    labelMappings[col] = mp;
  }
  const params: PreprocParams['encoding'] = {
    method: 'E2',
    label_mappings: labelMappings,
    feature_names: featureNames,
  };
  return { params, X: applyEncodingTransform(trainRows, params) };
}

function applyEncodingTransform(rows: ImputedRow[], params: PreprocParams['encoding']): number[][] {
  const e = params.method;
  if (e === 'E1' || e === 'E3') {
    const catCols: Array<'Sex' | 'Embarked' | 'Pclass'> =
      e === 'E1' ? ['Sex', 'Embarked', 'Pclass'] : ['Sex', 'Embarked'];
    const numCols: Array<'Pclass' | 'Age' | 'SibSp' | 'Parch' | 'Fare'> =
      e === 'E1' ? ['Age', 'SibSp', 'Parch', 'Fare'] : ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare'];
    const cats = params.categories || {};
    return rows.map((r) => {
      const vec: number[] = [];
      for (const c of numCols) vec.push(Number(r[c]));
      for (const col of catCols) {
        const list = cats[col] || [];
        for (const cat of list) {
          vec.push(String(r[col]) === String(cat) ? 1 : 0);
        }
      }
      return vec;
    });
  }

  // E2
  const mps = params.label_mappings || {};
  return rows.map((r) => [
    Number(r.Age),
    Number(r.SibSp),
    Number(r.Parch),
    Number(r.Fare),
    mps.Sex?.[String(r.Sex)] ?? -1,
    mps.Embarked?.[String(r.Embarked)] ?? -1,
    mps.Pclass?.[String(r.Pclass)] ?? -1,
  ]);
}

function applyScalingFit(
  X: number[][],
  s: ScalingMethod
): { params: PreprocParams['scaling']; X: number[][] } {
  const n = X.length;
  const d = X[0].length;
  if (s === 'S1') {
    const minArr = new Array(d).fill(Infinity);
    const maxArr = new Array(d).fill(-Infinity);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) {
        if (X[i][j] < minArr[j]) minArr[j] = X[i][j];
        if (X[i][j] > maxArr[j]) maxArr[j] = X[i][j];
      }
    }
    const scale = minArr.map((mn, j) => {
      const rng = maxArr[j] - mn;
      return rng === 0 ? 1 : rng;
    });
    const params: PreprocParams['scaling'] = { method: 'S1', min: minArr, max: maxArr, scale };
    return { params, X: applyScalingTransform(X, params) };
  }
  if (s === 'S2') {
    const meanArr = new Array(d).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) meanArr[j] += X[i][j];
    for (let j = 0; j < d; j++) meanArr[j] /= n;
    const varArr = new Array(d).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) {
        const diff = X[i][j] - meanArr[j];
        varArr[j] += diff * diff;
      }
    }
    const stdArr = varArr.map((v) => Math.sqrt(v / n));
    const scale = stdArr.map((st) => (st === 0 ? 1 : st));
    const params: PreprocParams['scaling'] = { method: 'S2', mean: meanArr, std: stdArr, scale };
    return { params, X: applyScalingTransform(X, params) };
  }
  if (s === 'S3') {
    const medArr = new Array(d).fill(0);
    const q25Arr = new Array(d).fill(0);
    const q75Arr = new Array(d).fill(0);
    const iqrArr = new Array(d).fill(0);
    const scale = new Array(d).fill(1);
    for (let j = 0; j < d; j++) {
      const col = new Array(n);
      for (let i = 0; i < n; i++) col[i] = X[i][j];
      col.sort((a, b) => a - b);
      medArr[j] = percentile(col, 50);
      q25Arr[j] = percentile(col, 25);
      q75Arr[j] = percentile(col, 75);
      iqrArr[j] = q75Arr[j] - q25Arr[j];
      scale[j] = iqrArr[j] === 0 ? 1 : iqrArr[j];
    }
    const params: PreprocParams['scaling'] = {
      method: 'S3',
      median: medArr,
      q25: q25Arr,
      q75: q75Arr,
      iqr: iqrArr,
      scale,
    };
    return { params, X: applyScalingTransform(X, params) };
  }
  // S4: row-wise L2
  const params: PreprocParams['scaling'] = { method: 'S4', norm: 'l2_rowwise' };
  return { params, X: applyScalingTransform(X, params) };
}

function applyScalingTransform(X: number[][], params: PreprocParams['scaling']): number[][] {
  const s = params.method;
  if (s === 'S1') {
    const mn = params.min!;
    const sc = params.scale!;
    return X.map((row) => row.map((v, j) => (v - mn[j]) / sc[j]));
  }
  if (s === 'S2') {
    const mu = params.mean!;
    const sc = params.scale!;
    return X.map((row) => row.map((v, j) => (v - mu[j]) / sc[j]));
  }
  if (s === 'S3') {
    const md = params.median!;
    const sc = params.scale!;
    return X.map((row) => row.map((v, j) => (v - md[j]) / sc[j]));
  }
  // S4
  return X.map((row) => {
    let normSq = 0;
    for (let j = 0; j < row.length; j++) normSq += row[j] * row[j];
    const norm = Math.sqrt(normSq);
    if (norm === 0) return row.map(() => 0);
    return row.map((v) => v / norm);
  });
}

export function transformWithSavedPreproc(
  rows: (TitanicRow | PassengerInput)[],
  params: PreprocParams
): number[][] {
  const imp = applyMissingTransform(rows, params.missing_value);
  const enc = applyEncodingTransform(imp, params.encoding);
  return applyScalingTransform(enc, params.scaling);
}

function fitTransformSplits(
  trainRows: TitanicRow[],
  valRows: TitanicRow[],
  testRows: TitanicRow[],
  cfg: PreprocConfig
) {
  const mFit = applyMissingFit(trainRows, cfg.missing);
  const valImp = applyMissingTransform(valRows, mFit.params);
  const testImp = applyMissingTransform(testRows, mFit.params);

  const eFit = applyEncodingFit(mFit.rows, cfg.encoding);
  const valEnc = applyEncodingTransform(valImp, eFit.params);
  const testEnc = applyEncodingTransform(testImp, eFit.params);

  const sFit = applyScalingFit(eFit.X, cfg.scaling);
  const Xval = applyScalingTransform(valEnc, sFit.params);
  const Xtest = applyScalingTransform(testEnc, sFit.params);

  const preproc: PreprocParams = {
    missing_value: mFit.params,
    encoding: eFit.params,
    scaling: sFit.params,
    feature_names: eFit.params.feature_names,
  };

  return {
    Xtrain: sFit.X,
    yTrain: mFit.rows.map((r) => r.Survived!),
    Xval,
    yVal: valRows.map((r) => r.Survived),
    Xtest,
    yTest: testRows.map((r) => r.Survived),
    preproc,
  };
}

// ---------- Metrics (exact Mann-Whitney U ROC-AUC with average ranks) ----------
export function computeRocAuc(yTrue: number[], yScore: number[]): number {
  let nPos = 0;
  let nNeg = 0;
  for (const y of yTrue) {
    if (y === 1) nPos++;
    else nNeg++;
  }
  if (nPos === 0 || nNeg === 0) return 0.5;
  const order = yScore.map((_, i) => i).sort((a, b) => {
    const diff = yScore[a] - yScore[b];
    return diff !== 0 ? diff : a - b;
  });
  const ranks = new Array<number>(yScore.length);
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && yScore[order[j + 1]] === yScore[order[i]]) j++;
    const avgRank = 0.5 * (i + j) + 1.0;
    for (let k = i; k <= j; k++) ranks[order[k]] = avgRank;
    i = j + 1;
  }
  let posRankSum = 0;
  for (let idx = 0; idx < yTrue.length; idx++) {
    if (yTrue[idx] === 1) posRankSum += ranks[idx];
  }
  return (posRankSum - (nPos * (nPos + 1)) / 2.0) / (nPos * nNeg);
}

function safeDiv(num: number, den: number): number {
  return den > 0 ? num / den : 0;
}

export function computeMetrics(
  yTrue: number[],
  yPred: number[],
  yScore: (number | null)[] | null
): Metrics {
  let tp = 0;
  let tn = 0;
  let fp = 0;
  let fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === 1 && yPred[i] === 1) tp++;
    else if (yTrue[i] === 0 && yPred[i] === 0) tn++;
    else if (yTrue[i] === 0 && yPred[i] === 1) fp++;
    else fn++;
  }
  const total = yTrue.length;
  const accuracy = safeDiv(tp + tn, total);
  const p1 = safeDiv(tp, tp + fp);
  const r1 = safeDiv(tp, tp + fn);
  const f1_1 = safeDiv(2 * p1 * r1, p1 + r1);
  const p0 = safeDiv(tn, tn + fn);
  const r0 = safeDiv(tn, tn + fp);
  const f1_0 = safeDiv(2 * p0 * r0, p0 + r0);

  let rocAuc: number | null = null;
  if (yScore && yScore.every((v) => v !== null && Number.isFinite(v))) {
    rocAuc = computeRocAuc(yTrue, yScore as number[]);
  }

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
    roc_auc: rocAuc,
    tp,
    tn,
    fp,
    fn,
    n_samples: total,
    confusion_matrix: [
      [tn, fp],
      [fn, tp],
    ],
  };
}

// ---------- Dataset Split Helper ----------
export function getSplits(dataset: DatasetPayload) {
  const byId = new Map<number, TitanicRow>();
  for (const r of dataset.rows) byId.set(r.PassengerId, r);
  const pick = (ids: number[]) =>
    ids
      .map((id) => byId.get(id))
      .filter((r): r is TitanicRow => Boolean(r))
      .sort((a, b) => a.PassengerId - b.PassengerId);
  return {
    trainRows: pick(dataset.splits.train_ids),
    valRows: pick(dataset.splits.val_complete_ids),
    testRows: pick(dataset.splits.test_complete_ids),
  };
}

// ---------- KNN ----------
function knnDist(a: number[], b: number[], metric: KnnMetric): number {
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

function knnPredictRowSortedLabels(
  x: number[],
  Xtrain: number[][],
  yTrain: number[],
  metric: KnnMetric
): number[] {
  const idxs = Xtrain.map((_, i) => i);
  const dists = Xtrain.map((tr) => knnDist(x, tr, metric));
  // Stable sort by distance then original index (matches numpy mergesort)
  idxs.sort((a, b) => {
    const diff = dists[a] - dists[b];
    return diff !== 0 ? diff : a - b;
  });
  return idxs.map((i) => yTrain[i]);
}

function knnVoteFromSorted(sortedLabels: number[], k: number): { pred: number; prob: number } {
  let votes1 = 0;
  const effK = Math.min(k, sortedLabels.length);
  for (let i = 0; i < effK; i++) if (sortedLabels[i] === 1) votes1++;
  const votes0 = effK - votes1;
  const pred = votes1 > votes0 ? 1 : votes0 > votes1 ? 0 : sortedLabels[0];
  return { pred, prob: votes1 / effK };
}

// Deterministic stratified K-fold split (uniform Fisher-Yates shuffle)
function stratifiedKFolds(rows: TitanicRow[], nFolds: number, seed = 42): Array<{ train: TitanicRow[]; val: TitanicRow[] }> {
  const pos = rows.filter((r) => r.Survived === 1);
  const neg = rows.filter((r) => r.Survived === 0);

  let s = seed >>> 0;
  const rand = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const uniformShuffle = <T,>(arr: T[]) => {
    const out = [...arr];
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = out[i];
      out[i] = out[j];
      out[j] = tmp;
    }
    return out;
  };

  const posS = uniformShuffle(pos);
  const negS = uniformShuffle(neg);
  const foldBuckets: TitanicRow[][] = Array.from({ length: nFolds }, () => []);
  posS.forEach((r, i) => foldBuckets[i % nFolds].push(r));
  negS.forEach((r, i) => foldBuckets[i % nFolds].push(r));

  return foldBuckets.map((valRows, fIdx) => ({
    val: valRows.sort((a, b) => a.PassengerId - b.PassengerId),
    train: foldBuckets
      .flatMap((b, j) => (j === fIdx ? [] : b))
      .sort((a, b) => a.PassengerId - b.PassengerId),
  }));
}

export function runLiveKnn(dataset: DatasetPayload, cfg: KnnConfig): RunResult {
  const t0 = performance.now();
  const { trainRows, valRows, testRows } = getSplits(dataset);
  const { Xtrain, yTrain, Xval, yVal, Xtest, yTest, preproc } = fitTransformSplits(
    trainRows,
    valRows,
    testRows,
    cfg.preproc
  );

  const kMethod: KSelectionMethod = cfg.kMethod || 'manual';
  const kCandidates = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25].filter((k) => k <= Xtrain.length);
  const autoCandidates = kCandidates.filter((k) => k <= 19);

  const valSorted = Xval.map((x) => knnPredictRowSortedLabels(x, Xtrain, yTrain, cfg.metric));
  const testSorted = Xtest.map((x) => knnPredictRowSortedLabels(x, Xtrain, yTrain, cfg.metric));

  // Optional 5-fold stratified CV inside training rows (strictly no leakage)
  const cvMap = new Map<number, { cvF1: number; cvAcc: number }>();
  if (kMethod === 'cv5') {
    const cvBaseRows = cfg.preproc.missing === 'M3' ? trainRows.filter(isRowComplete) : trainRows;
    const folds = stratifiedKFolds(cvBaseRows, 5, 42);
    const foldData = folds.map((fold) => {
      const mFit = applyMissingFit(fold.train, cfg.preproc.missing);
      const valImp = applyMissingTransform(fold.val, mFit.params);
      const eFit = applyEncodingFit(mFit.rows, cfg.preproc.encoding);
      const valEnc = applyEncodingTransform(valImp, eFit.params);
      const sFit = applyScalingFit(eFit.X, cfg.preproc.scaling);
      const XfVal = applyScalingTransform(valEnc, sFit.params);
      const yfTr = mFit.rows.map((r) => r.Survived!);
      const yfVal = valImp.map((r) => r.Survived!);
      const sorted = XfVal.map((x) => knnPredictRowSortedLabels(x, sFit.X, yfTr, cfg.metric));
      return { sorted, yfVal, maxK: sFit.X.length };
    });

    for (const k of autoCandidates) {
      let f1Sum = 0;
      let accSum = 0;
      let count = 0;
      for (const fd of foldData) {
        if (k > fd.maxK) continue;
        const vr = fd.sorted.map((s) => knnVoteFromSorted(s, k));
        const m = computeMetrics(
          fd.yfVal,
          vr.map((r) => r.pred),
          vr.map((r) => r.prob)
        );
        f1Sum += m.f1_c1;
        accSum += m.accuracy;
        count += 1;
      }
      if (count > 0) {
        cvMap.set(k, { cvF1: f1Sum / count, cvAcc: accSum / count });
      }
    }
  }

  // Validation K sweep curve
  const kCurve = kCandidates.map((k) => {
    const vr = valSorted.map((s) => knnVoteFromSorted(s, k));
    const m = computeMetrics(
      yVal,
      vr.map((r) => r.pred),
      vr.map((r) => r.prob)
    );
    const cv = cvMap.get(k);
    return {
      k,
      valF1: m.f1_c1,
      valAcc: m.accuracy,
      valAuc: m.roc_auc,
      cvF1: cv?.cvF1,
      cvAcc: cv?.cvAcc,
    };
  });

  // Choose K based on selected method
  let chosenK = cfg.k;
  if (kMethod === 'val' && autoCandidates.length > 0) {
    const pool = kCurve.filter((p) => p.k <= 19);
    const best = pool.reduce((b, c) =>
      c.valF1 > b.valF1 + 1e-12 || (Math.abs(c.valF1 - b.valF1) <= 1e-12 && c.valAcc > b.valAcc)
        ? c
        : b
    );
    chosenK = best.k;
  } else if (kMethod === 'cv5' && cvMap.size > 0) {
    const pool = kCurve.filter((p) => p.cvF1 !== undefined);
    const best = pool.reduce((b, c) =>
      (c.cvF1 ?? -1) > (b.cvF1 ?? -1) + 1e-12 ||
      (Math.abs((c.cvF1 ?? -1) - (b.cvF1 ?? -1)) <= 1e-12 && (c.cvAcc ?? -1) > (b.cvAcc ?? -1))
        ? c
        : b
    );
    chosenK = best.k;
  }

  const valRes = valSorted.map((s) => knnVoteFromSorted(s, chosenK));
  const testRes = testSorted.map((s) => knnVoteFromSorted(s, chosenK));

  const valPreds = valRes.map((r) => r.pred);
  const valScores = valRes.map((r) => r.prob);
  const testPreds = testRes.map((r) => r.pred);
  const testScores = testRes.map((r) => r.prob);

  const elapsed = performance.now() - t0;
  const pId = preprocIdOf(cfg.preproc);
  const methodTag =
    kMethod === 'cv5'
      ? 'Auto 5-Fold CV'
      : kMethod === 'val'
        ? 'Auto Val Set'
        : 'Manual K';

  return {
    id: `live_knn_${kMethod}_${cfg.metric}_K${chosenK}_${pId}`,
    label: `KNN (K=${chosenK}, ${cfg.metric === 'manhattan' ? 'Manhattan' : 'Euclidean'})`,
    subtitle: `Live · ${methodTag} · ${pId} · ${preproc.feature_names.length} features`,
    family: 'knn',
    mode: 'live',
    preprocId: pId,
    featureNames: preproc.feature_names,
    nTrainUsed: Xtrain.length,
    nValUsed: Xval.length,
    nTestUsed: Xtest.length,
    trainTimeMs: elapsed,
    valMetrics: computeMetrics(yVal, valPreds, valScores),
    testMetrics: computeMetrics(yTest, testPreds, testScores),
    valPreds,
    valScores,
    testPreds,
    testScores,
    supportsScore: true,
    kCurve,
    selectedK: chosenK,
    kMethodUsed: kMethod,
    predictOne: (passenger) => {
      const [x] = transformWithSavedPreproc([passenger], preproc);
      const sorted = knnPredictRowSortedLabels(x, Xtrain, yTrain, cfg.metric);
      const v = knnVoteFromSorted(sorted, chosenK);
      return { pred: v.pred, score: v.prob, isProb: true };
    },
  };
}

// ---------- Neural Helpers ----------
function sigmoidScalar(z: number): number {
  const c = Math.max(-500, Math.min(500, z));
  return 1 / (1 + Math.exp(-c));
}

function singleActForward(z: number, act: SingleUnitActivation): number {
  switch (act) {
    case 'Step':
      return z >= 0 ? 1 : 0;
    case 'Sigmoid':
      return sigmoidScalar(z);
    case 'Tanh':
      return Math.tanh(z);
    case 'Linear':
      return z;
    case 'ReLU':
      return Math.max(0, z);
    case 'Leaky ReLU':
      return z >= 0 ? z : 0.01 * z;
    case 'Softsign':
      return z / (1 + Math.abs(z));
  }
}

function singleActPred(z: number, out: number, act: SingleUnitActivation, thr: number): number {
  if (act === 'ReLU') return out > 0 ? 1 : 0;
  if (act === 'Sigmoid') return out >= thr ? 1 : 0;
  if (act === 'Step') return z >= 0 ? 1 : 0;
  return out >= 0 ? 1 : 0;
}

export function runLiveNeural(dataset: DatasetPayload, cfg: NeuralConfig): RunResult {
  const t0 = performance.now();
  const { trainRows, valRows, testRows } = getSplits(dataset);
  const { Xtrain, yTrain, Xval, yVal, Xtest, yTest, preproc } = fitTransformSplits(
    trainRows,
    valRows,
    testRows,
    cfg.preproc
  );
  const n = Xtrain.length;
  const d = Xtrain[0].length;
  const rng = createRng(cfg.seed);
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
      const dw = new Array<number>(d).fill(0);
      let db = 0;

      for (let i = 0; i < n; i++) {
        let z = b;
        const xi = Xtrain[i];
        for (let j = 0; j < d; j++) z += xi[j] * w[j];
        const out = singleActForward(z, act);
        if (!Number.isFinite(z) || !Number.isFinite(out)) {
          diverged = true;
          divergeReason = `Non-finite forward activation at epoch ${ep}`;
          break;
        }
        let dz = 0;
        if (act === 'Step') {
          const err = yTrain[i] - out;
          if (yTrain[i] !== out) loss += 1;
          dz = -err / n;
        } else if (act === 'Sigmoid') {
          const oc = Math.max(1e-12, Math.min(1 - 1e-12, out));
          loss += -(yTrain[i] * Math.log(oc) + (1 - yTrain[i]) * Math.log(1 - oc));
          dz = (out - yTrain[i]) / n;
        } else if (act === 'Tanh') {
          const e = out - ySigned[i];
          loss += e * e;
          dz = (2 / n) * e * (1 - out * out);
        } else if (act === 'Linear') {
          const e = out - ySigned[i];
          loss += e * e;
          dz = (2 / n) * e;
        } else if (act === 'ReLU') {
          const e = out - yTrain[i];
          loss += e * e;
          dz = (2 / n) * e * (z > 0 ? 1 : 0);
        } else if (act === 'Leaky ReLU') {
          const e = out - ySigned[i];
          loss += e * e;
          dz = (2 / n) * e * (z >= 0 ? 1 : 0.01);
        } else {
          // Softsign
          const e = out - ySigned[i];
          loss += e * e;
          const denom = 1 + Math.abs(z);
          dz = (2 / n) * e * (1 / (denom * denom));
        }
        db += dz;
        for (let j = 0; j < d; j++) dw[j] += xi[j] * dz;
      }

      if (diverged) break;
      loss /= n;

      if (!Number.isFinite(loss) || loss > 1e8 || dw.some((v) => !Number.isFinite(v))) {
        diverged = true;
        divergeReason = `Overflow/divergence at epoch ${ep}`;
        break;
      }
      lossHistory.push(loss);
      for (let j = 0; j < d; j++) w[j] -= cfg.lr * dw[j];
      b -= cfg.lr * db;

      const wNorm = Math.sqrt(w.reduce((acc, v) => acc + v * v, 0));
      if (!Number.isFinite(b) || !Number.isFinite(wNorm) || wNorm > 1e8) {
        diverged = true;
        divergeReason = `Weight explosion at epoch ${ep}`;
        break;
      }
    }

    const supportsScore = act !== 'Step';
    const evalMatrix = (X: number[][]) => {
      const preds: number[] = [];
      const scores: (number | null)[] = [];
      for (const xi of X) {
        let z = b;
        for (let j = 0; j < d; j++) z += xi[j] * w[j];
        const out = singleActForward(z, act);
        preds.push(diverged || !Number.isFinite(out) ? 0 : singleActPred(z, out, act, cfg.threshold));
        scores.push(diverged || !supportsScore || !Number.isFinite(out) ? null : out);
      }
      return { preds, scores };
    };

    const valE = evalMatrix(Xval);
    const testE = evalMatrix(Xtest);
    const lossLabel =
      act === 'Sigmoid'
        ? 'Binary Cross-Entropy'
        : act === 'Step'
          ? '0-1 Mistake Rate'
          : act === 'ReLU'
            ? 'MSE on {0, 1}'
            : 'MSE on {-1, +1}';

    return {
      id: `live_ff_${act}_LR${cfg.lr}_EP${cfg.epochs}_${pId}`,
      label: `Single-Layer FF (${act})`,
      subtitle: `Live · 0 hidden · LR=${cfg.lr} · EP=${cfg.epochs} · ${pId}`,
      family: 'neural',
      mode: 'live',
      preprocId: pId,
      featureNames: preproc.feature_names,
      nTrainUsed: n,
      nValUsed: Xval.length,
      nTestUsed: Xtest.length,
      trainTimeMs: performance.now() - t0,
      valMetrics: computeMetrics(yVal, valE.preds, supportsScore && !diverged ? valE.scores : null),
      testMetrics: computeMetrics(yTest, testE.preds, supportsScore && !diverged ? testE.scores : null),
      valPreds: valE.preds,
      valScores: valE.scores,
      testPreds: testE.preds,
      testScores: testE.scores,
      lossHistory,
      lossLabel,
      diverged,
      divergeReason,
      supportsScore: supportsScore && !diverged,
      predictOne: (passenger) => {
        const [xi] = transformWithSavedPreproc([passenger], preproc);
        let z = b;
        for (let j = 0; j < d; j++) z += xi[j] * w[j];
        const out = singleActForward(z, act);
        return {
          pred: singleActPred(z, out, act, cfg.threshold),
          score: supportsScore && !diverged ? out : null,
          isProb: act === 'Sigmoid',
        };
      },
    };
  }

  // ---------- 1-Hidden-Layer MLP (default 3 hidden neurons) ----------
  const h = cfg.hiddenNeurons;
  const act = cfg.mlpActivation;
  const scale1 = act === 'relu' || act === 'leaky_relu' ? Math.sqrt(2 / d) : Math.sqrt(1 / d);
  const scale2 = Math.sqrt(1 / h);

  const W1: number[][] = Array.from({ length: d }, () =>
    Array.from({ length: h }, () => rng.nextNormal(0, scale1))
  );
  const b1 = new Array<number>(h).fill(0);
  const W2 = Array.from({ length: h }, () => rng.nextNormal(0, scale2));
  let b2 = 0;

  const hFwd = (z: number) => {
    if (act === 'tanh') return Math.tanh(z);
    if (act === 'sigmoid') return sigmoidScalar(z);
    if (act === 'relu') return Math.max(0, z);
    return z >= 0 ? z : 0.01 * z;
  };
  const hDeriv = (z: number, a: number) => {
    if (act === 'tanh') return 1 - a * a;
    if (act === 'sigmoid') return a * (1 - a);
    if (act === 'relu') return z > 0 ? 1 : 0;
    return z >= 0 ? 1 : 0.01;
  };

  const lossHistory: number[] = [];
  let diverged = false;
  let divergeReason: string | null = null;

  for (let ep = 1; ep <= cfg.epochs; ep++) {
    let loss = 0;
    const dW1: number[][] = Array.from({ length: d }, () => new Array<number>(h).fill(0));
    const db1 = new Array<number>(h).fill(0);
    const dW2 = new Array<number>(h).fill(0);
    let db2 = 0;

    for (let i = 0; i < n; i++) {
      const xi = Xtrain[i];
      const Z1 = new Array<number>(h);
      const A1 = new Array<number>(h);
      let z2 = b2;
      for (let k = 0; k < h; k++) {
        let s = b1[k];
        for (let j = 0; j < d; j++) s += xi[j] * W1[j][k];
        Z1[k] = s;
        A1[k] = hFwd(s);
        z2 += A1[k] * W2[k];
      }
      const a2 = sigmoidScalar(z2);
      const yc = Math.max(1e-12, Math.min(1 - 1e-12, a2));
      loss += -(yTrain[i] * Math.log(yc) + (1 - yTrain[i]) * Math.log(1 - yc));

      const dz2 = (a2 - yTrain[i]) / n;
      db2 += dz2;
      for (let k = 0; k < h; k++) {
        dW2[k] += A1[k] * dz2;
        const dA1 = dz2 * W2[k];
        const dZ1 = dA1 * hDeriv(Z1[k], A1[k]);
        db1[k] += dZ1;
        for (let j = 0; j < d; j++) dW1[j][k] += xi[j] * dZ1;
      }
    }

    loss /= n;
    if (!Number.isFinite(loss) || loss > 1e8) {
      diverged = true;
      divergeReason = `Overflow/divergence at epoch ${ep}`;
      break;
    }
    lossHistory.push(loss);

    for (let k = 0; k < h; k++) {
      W2[k] -= cfg.lr * dW2[k];
      b1[k] -= cfg.lr * db1[k];
      for (let j = 0; j < d; j++) W1[j][k] -= cfg.lr * dW1[j][k];
    }
    b2 -= cfg.lr * db2;
  }

  const forwardOne = (xi: number[]) => {
    let z2 = b2;
    for (let k = 0; k < h; k++) {
      let s = b1[k];
      for (let j = 0; j < d; j++) s += xi[j] * W1[j][k];
      z2 += hFwd(s) * W2[k];
    }
    return sigmoidScalar(z2);
  };

  const valScores = Xval.map(forwardOne);
  const valPreds = valScores.map((p) => (p >= cfg.threshold ? 1 : 0));
  const testScores = Xtest.map(forwardOne);
  const testPreds = testScores.map((p) => (p >= cfg.threshold ? 1 : 0));
  const trainableParams = d * h + h + h + 1;

  return {
    id: `live_mlp${h}_${act}_LR${cfg.lr}_EP${cfg.epochs}_${pId}`,
    label: `MLP (${h} hidden, ${act})`,
    subtitle: `Live · ${trainableParams} params · LR=${cfg.lr} · EP=${cfg.epochs} · ${pId}`,
    family: 'neural',
    mode: 'live',
    preprocId: pId,
    featureNames: preproc.feature_names,
    nTrainUsed: n,
    nValUsed: Xval.length,
    nTestUsed: Xtest.length,
    trainTimeMs: performance.now() - t0,
    valMetrics: computeMetrics(yVal, valPreds, valScores),
    testMetrics: computeMetrics(yTest, testPreds, testScores),
    valPreds,
    valScores,
    testPreds,
    testScores,
    lossHistory,
    lossLabel: 'Training BCE Loss',
    diverged,
    divergeReason,
    supportsScore: !diverged,
    predictOne: (passenger) => {
      const [xi] = transformWithSavedPreproc([passenger], preproc);
      const p = forwardOne(xi);
      return { pred: p >= cfg.threshold ? 1 : 0, score: p, isProb: true };
    },
  };
}

// ---------- Saved Model Loader & Evaluator ----------
export function evaluateSavedModel(
  dataset: DatasetPayload,
  entry: SavedModelEntry
): RunResult {
  const t0 = performance.now();
  const { valRows, testRows } = getSplits(dataset);
  const Xval = transformWithSavedPreproc(valRows, entry.preprocessing);
  const Xtest = transformWithSavedPreproc(testRows, entry.preprocessing);
  const yVal = valRows.map((r) => r.Survived);
  const yTest = testRows.map((r) => r.Survived);
  const key = entry.key;
  const cfg = entry.config;
  const pId =
    cfg.preprocessing_id ||
    cfg.exp_id ||
    `${entry.preprocessing.missing_value.method}_${entry.preprocessing.encoding.method}_${entry.preprocessing.scaling.method}`;

  if (key === 'best_knn_cv' || key === 'best_knn_val') {
    const Xtrain: number[][] = entry.weights.X_train;
    const yTrain: number[] = entry.weights.y_train;
    const k: number = Number(entry.weights.k[0]);
    const metric: KnnMetric = String(entry.weights.metric[0]) as KnnMetric;

    const valRes = Xval.map((x) => {
      const s = knnPredictRowSortedLabels(x, Xtrain, yTrain, metric);
      return knnVoteFromSorted(s, k);
    });
    const testRes = Xtest.map((x) => {
      const s = knnPredictRowSortedLabels(x, Xtrain, yTrain, metric);
      return knnVoteFromSorted(s, k);
    });

    const valPreds = valRes.map((r) => r.pred);
    const valScores = valRes.map((r) => r.prob);
    const testPreds = testRes.map((r) => r.pred);
    const testScores = testRes.map((r) => r.prob);

    return {
      id: key,
      label:
        key === 'best_knn_cv'
          ? `Saved KNN CV (K=${k}, ${metric === 'manhattan' ? 'Manhattan' : 'Euclidean'})`
          : `Saved KNN Val (K=${k}, ${metric === 'manhattan' ? 'Manhattan' : 'Euclidean'})`,
      subtitle: `Saved checkpoint · ${pId} · ${Xtrain.length} train pts`,
      family: 'knn',
      mode: 'saved',
      preprocId: pId,
      featureNames: entry.preprocessing.feature_names,
      nTrainUsed: Xtrain.length,
      nValUsed: Xval.length,
      nTestUsed: Xtest.length,
      trainTimeMs: performance.now() - t0,
      valMetrics: computeMetrics(yVal, valPreds, valScores),
      testMetrics: computeMetrics(yTest, testPreds, testScores),
      valPreds,
      valScores,
      testPreds,
      testScores,
      supportsScore: true,
      predictOne: (passenger) => {
        const [x] = transformWithSavedPreproc([passenger], entry.preprocessing);
        const s = knnPredictRowSortedLabels(x, Xtrain, yTrain, metric);
        const v = knnVoteFromSorted(s, k);
        return { pred: v.pred, score: v.prob, isProb: true };
      },
    };
  }

  if (key === 'best_mlp_3hidden') {
    const W1: number[][] = entry.weights.W1;
    const b1: number[] = entry.weights.b1;
    const W2: number[][] = entry.weights.W2;
    const b2: number = Number(entry.weights.b2[0]);
    const act: string = cfg.hidden_activation;
    const thr: number = Number(cfg.threshold ?? 0.5);

    const hFwd = (z: number) => {
      if (act === 'tanh') return Math.tanh(z);
      if (act === 'sigmoid') return sigmoidScalar(z);
      if (act === 'relu') return Math.max(0, z);
      return z >= 0 ? z : 0.01 * z;
    };

    const fwd = (xi: number[]) => {
      const h = b1.length;
      let z2 = b2;
      for (let k = 0; k < h; k++) {
        let s = b1[k];
        for (let j = 0; j < xi.length; j++) s += xi[j] * W1[j][k];
        z2 += hFwd(s) * W2[k][0];
      }
      return sigmoidScalar(z2);
    };

    const valScores = Xval.map(fwd);
    const valPreds = valScores.map((p) => (p >= thr ? 1 : 0));
    const testScores = Xtest.map(fwd);
    const testPreds = testScores.map((p) => (p >= thr ? 1 : 0));

    return {
      id: key,
      label: `Saved MLP-3 (${act}, LR=${cfg.lr}, EP=${cfg.epochs})`,
      subtitle: `Saved checkpoint · ${cfg.trainable_params || 37} params · ${pId}`,
      family: 'neural',
      mode: 'saved',
      preprocId: pId,
      featureNames: entry.preprocessing.feature_names,
      nTrainUsed: cfg.n_train || 623,
      nValUsed: Xval.length,
      nTestUsed: Xtest.length,
      trainTimeMs: performance.now() - t0,
      valMetrics: computeMetrics(yVal, valPreds, valScores),
      testMetrics: computeMetrics(yTest, testPreds, testScores),
      valPreds,
      valScores,
      testPreds,
      testScores,
      lossLabel: 'Training BCE Loss',
      supportsScore: true,
      predictOne: (passenger) => {
        const [x] = transformWithSavedPreproc([passenger], entry.preprocessing);
        const p = fwd(x);
        return { pred: p >= thr ? 1 : 0, score: p, isProb: true };
      },
    };
  }

  // best_feedforward or baseline_sigmoid_ff
  const w: number[] = entry.weights.weights;
  const b: number = Number(entry.weights.bias[0]);
  const lossHistory: number[] = entry.weights.loss_history || [];
  const act: SingleUnitActivation =
    key === 'baseline_sigmoid_ff' ? 'Sigmoid' : (cfg.activation as SingleUnitActivation);
  const thr = key === 'baseline_sigmoid_ff' ? Number(cfg.hyperparameters?.threshold ?? 0.5) : 0.5;
  const supportsScore = act !== 'Step';

  const fwdOne = (xi: number[]) => {
    let z = b;
    for (let j = 0; j < w.length; j++) z += xi[j] * w[j];
    const out = singleActForward(z, act);
    return { pred: singleActPred(z, out, act, thr), out };
  };

  const valE = Xval.map(fwdOne);
  const testE = Xtest.map(fwdOne);
  const valPreds = valE.map((r) => r.pred);
  const valScores = valE.map((r) => (supportsScore ? r.out : null));
  const testPreds = testE.map((r) => r.pred);
  const testScores = testE.map((r) => (supportsScore ? r.out : null));

  return {
    id: key,
    label:
      key === 'baseline_sigmoid_ff'
        ? `Saved Baseline FF (Sigmoid, thr=${thr})`
        : `Saved Single-Layer FF (${act})`,
    subtitle: `Saved checkpoint · ${pId} · LR=${cfg.lr ?? cfg.hyperparameters?.lr} · EP=${cfg.epochs ?? cfg.hyperparameters?.epochs}`,
    family: 'neural',
    mode: 'saved',
    preprocId: pId,
    featureNames: entry.preprocessing.feature_names,
    nTrainUsed: cfg.n_train || 623,
    nValUsed: Xval.length,
    nTestUsed: Xtest.length,
    trainTimeMs: performance.now() - t0,
    valMetrics: computeMetrics(yVal, valPreds, supportsScore ? valScores : null),
    testMetrics: computeMetrics(yTest, testPreds, supportsScore ? testScores : null),
    valPreds,
    valScores,
    testPreds,
    testScores,
    lossHistory,
    lossLabel: act === 'Sigmoid' ? 'Training BCE Loss' : 'Training MSE Loss',
    supportsScore,
    predictOne: (passenger) => {
      const [x] = transformWithSavedPreproc([passenger], entry.preprocessing);
      const r = fwdOne(x);
      return { pred: r.pred, score: supportsScore ? r.out : null, isProb: act === 'Sigmoid' };
    },
  };
}
