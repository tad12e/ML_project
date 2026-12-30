import type { Metrics, RunResult } from './types';

export interface VerdictPolicy {
  id: string;
  label: string;
  desc: string;
  weights: Record<string, number>;
}

export const VERDICT_POLICIES: VerdictPolicy[] = [
  {
    id: 'balanced',
    label: 'Balanced Overall',
    desc: 'Macro-F1 (25%) · F1 C1 (25%) · ROC-AUC (25%) · Accuracy (15%) · Stability (10%)',
    weights: { macro_f1: 0.25, f1_c1: 0.25, roc_auc: 0.25, accuracy: 0.15, stability: 0.10 },
  },
  {
    id: 'f1',
    label: 'F1-Focused',
    desc: 'Survivor F1 (45%) · Macro-F1 (35%) · ROC-AUC (15%) · Stability (5%)',
    weights: { macro_f1: 0.35, f1_c1: 0.45, roc_auc: 0.15, stability: 0.05 },
  },
  {
    id: 'auc',
    label: 'ROC-AUC / Ranking',
    desc: 'ROC-AUC (55%) · Macro-F1 (20%) · Accuracy (15%) · Stability (10%)',
    weights: { macro_f1: 0.20, roc_auc: 0.55, accuracy: 0.15, stability: 0.10 },
  },
  {
    id: 'recall',
    label: 'High Recall (Catch Survivors)',
    desc: 'Recall C1 (50%) · F1 C1 (25%) · ROC-AUC (15%) · Accuracy (10%)',
    weights: { f1_c1: 0.25, roc_auc: 0.15, accuracy: 0.10, recall_c1: 0.50 },
  },
  {
    id: 'precision',
    label: 'High Precision (Low False Positives)',
    desc: 'Precision C1 (50%) · F1 C1 (25%) · Accuracy (15%) · Stability (10%)',
    weights: { f1_c1: 0.25, accuracy: 0.15, stability: 0.10, precision_c1: 0.50 },
  },
  {
    id: 'stability',
    label: 'Most Generalizable',
    desc: 'Stability (40%) · Macro-F1 (25%) · ROC-AUC (20%) · Accuracy (15%)',
    weights: { macro_f1: 0.25, roc_auc: 0.20, accuracy: 0.15, stability: 0.40 },
  },
];

export interface ScorecardRow {
  key: string;
  label: string;
  a: number | null;
  b: number | null;
  fmt: 'pct' | 'dec';
  higherBetter: boolean;
  rowWinner: 'A' | 'B' | 'tie' | '—';
}

export interface VerdictResult {
  winner: 'A' | 'B' | 'tie';
  scoreA: number;
  scoreB: number;
  scoreDiff: number;
  winsA: number;
  winsB: number;
  ties: number;
  scorecard: ScorecardRow[];
  winReasons: string[];
  tradeOffs: string[];
  summary: string;
  policy: VerdictPolicy;
}

function stabilityScore(valM: Metrics, testM: Metrics): number {
  const gap = Math.abs((valM.accuracy ?? 0) - (testM.accuracy ?? 0)) * 0.5 +
    Math.abs((valM.f1_c1 ?? 0) - (testM.f1_c1 ?? 0)) * 0.5;
  return Math.max(0, 1 - gap * 2);
}

export function computeVerdict(modelA: RunResult, modelB: RunResult, split: 'val' | 'test', policyId = 'balanced'): VerdictResult {
  const policy = VERDICT_POLICIES.find((p) => p.id === policyId) || VERDICT_POLICIES[0];
  const rawW = policy.weights;
  const evalA = split === 'test' ? modelA.testMetrics : modelA.valMetrics;
  const evalB = split === 'test' ? modelB.testMetrics : modelB.valMetrics;

  const gapA = Math.abs(modelA.valMetrics.f1_c1 - modelA.testMetrics.f1_c1);
  const gapB = Math.abs(modelB.valMetrics.f1_c1 - modelB.testMetrics.f1_c1);
  const accGapA = Math.abs(modelA.valMetrics.accuracy - modelA.testMetrics.accuracy);
  const accGapB = Math.abs(modelB.valMetrics.accuracy - modelB.testMetrics.accuracy);

  const comp = (m: Metrics, stab: number): Record<string, number> => ({
    accuracy: m.accuracy ?? 0,
    f1_c1: m.f1_c1 ?? 0,
    macro_f1: m.macro_f1 ?? 0,
    roc_auc: m.roc_auc ?? 0.5,
    recall_c1: m.recall_c1 ?? 0,
    precision_c1: m.precision_c1 ?? 0,
    stability: stab,
  });

  const vA = comp(evalA, stabilityScore(modelA.valMetrics, modelA.testMetrics));
  const vB = comp(evalB, stabilityScore(modelB.valMetrics, modelB.testMetrics));

  let totalW = 0, scoreA = 0, scoreB = 0;
  for (const [k, w] of Object.entries(rawW)) {
    if (!w || w <= 0) continue;
    totalW += w;
    scoreA += w * (vA[k] ?? 0);
    scoreB += w * (vB[k] ?? 0);
  }
  if (totalW > 0) {
    scoreA /= totalW;
    scoreB /= totalW;
  }
  if (modelA.diverged) scoreA = 0;
  if (modelB.diverged) scoreB = 0;

  const scoreDiff = scoreA - scoreB;
  const winner: 'A' | 'B' | 'tie' = Math.abs(scoreDiff) < 0.002 ? 'tie' : scoreDiff > 0 ? 'A' : 'B';

  const baseRows: Omit<ScorecardRow, 'rowWinner'>[] = [
    { key: 'accuracy', label: 'Accuracy', a: evalA.accuracy, b: evalB.accuracy, fmt: 'pct', higherBetter: true },
    { key: 'f1_c1', label: 'Survivor F1 (C1)', a: evalA.f1_c1, b: evalB.f1_c1, fmt: 'pct', higherBetter: true },
    { key: 'macro_f1', label: 'Macro-F1', a: evalA.macro_f1, b: evalB.macro_f1, fmt: 'pct', higherBetter: true },
    { key: 'roc_auc', label: 'ROC-AUC', a: evalA.roc_auc, b: evalB.roc_auc, fmt: 'dec', higherBetter: true },
    { key: 'precision_c1', label: 'Precision (C1)', a: evalA.precision_c1, b: evalB.precision_c1, fmt: 'pct', higherBetter: true },
    { key: 'recall_c1', label: 'Recall (C1)', a: evalA.recall_c1, b: evalB.recall_c1, fmt: 'pct', higherBetter: true },
    { key: 'f1_c0', label: 'Non-Survivor F1 (C0)', a: evalA.f1_c0, b: evalB.f1_c0, fmt: 'pct', higherBetter: true },
    { key: 'gap_f1', label: 'Val→Test F1 Drop', a: gapA, b: gapB, fmt: 'pct', higherBetter: false },
    { key: 'gap_acc', label: 'Val→Test Acc Drop', a: accGapA, b: accGapB, fmt: 'pct', higherBetter: false },
  ];

  const scorecard: ScorecardRow[] = baseRows.map((row) => {
    if (row.a == null || row.b == null) return { ...row, rowWinner: '—' };
    const diff = row.higherBetter ? row.a - row.b : row.b - row.a;
    return { ...row, rowWinner: Math.abs(diff) < 1e-4 ? 'tie' : diff > 0 ? 'A' : 'B' };
  });

  const winsA = scorecard.filter((r) => r.rowWinner === 'A').length;
  const winsB = scorecard.filter((r) => r.rowWinner === 'B').length;
  const ties = scorecard.filter((r) => r.rowWinner === 'tie').length;

  const winReasons: string[] = [];
  const tradeOffs: string[] = [];
  if (winner !== 'tie') {
    for (const r of scorecard) {
      if (r.rowWinner === winner) {
        const d = Math.abs((r.a ?? 0) - (r.b ?? 0)) * 100;
        if (d >= 0.3) winReasons.push(`${r.label} (${r.higherBetter ? '+' : '-'}${d.toFixed(1)} pp)`);
      } else if (r.rowWinner !== 'tie' && r.rowWinner !== '—') {
        const d = Math.abs((r.a ?? 0) - (r.b ?? 0)) * 100;
        if (d >= 0.3) tradeOffs.push(`${r.label} (${d.toFixed(1)} pp behind)`);
      }
    }
  }

  let summary = '';
  if (winner === 'tie') {
    summary = `Both models are effectively tied under "${policy.label}" (${(scoreA * 100).toFixed(1)} vs ${(scoreB * 100).toFixed(1)} composite). Choose based on interpretability or deployment simplicity.`;
  } else {
    const winModel = winner === 'A' ? modelA : modelB;
    summary = winModel.diverged
      ? 'Both models diverged — adjust hyperparameters before choosing.'
      : `${winModel.label} wins under "${policy.label}" with a composite score of ${(Math.max(scoreA, scoreB) * 100).toFixed(1)} vs ${(Math.min(scoreA, scoreB) * 100).toFixed(1)} (+${(Math.abs(scoreDiff) * 100).toFixed(1)} pts), taking ${winner === 'A' ? winsA : winsB} of ${scorecard.length} criteria.`;
  }

  return {
    winner, scoreA, scoreB, scoreDiff, winsA, winsB, ties, scorecard,
    winReasons: winReasons.slice(0, 4),
    tradeOffs: tradeOffs.slice(0, 3),
    summary, policy,
  };
}
