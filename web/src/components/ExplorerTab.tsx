import React, { useMemo, useState } from 'react';
import { Search, ArrowUpDown } from 'lucide-react';
import { ExperimentsPayload } from '../ml/types';

type TableKey =
  | 'final_test_table'
  | 'comparison_mlp3_vs_knn'
  | 'baselines_36'
  | 'knn_cv_20'
  | 'knn_val_20'
  | 'ff_84'
  | 'mlp3_64';

interface TableDef {
  key: TableKey;
  label: string;
  desc: string;
  columns: Array<{ key: string; label: string; fmt?: 'pct' | 'dec' | 'int' }>;
  defaultSort: string;
}

const TABLES: TableDef[] = [
  {
    key: 'final_test_table',
    label: 'Final Test Summary',
    desc: 'Held-out test set comparison (n=105) from the extended evaluation.',
    defaultSort: 'Accuracy',
    columns: [
      { key: 'Model', label: 'Model' },
      { key: 'Preprocessing', label: 'Preproc' },
      { key: 'Accuracy', label: 'Accuracy', fmt: 'pct' },
      { key: 'Survivor F1 (C1)', label: 'F1 (C1)', fmt: 'pct' },
      { key: 'Macro-F1', label: 'Macro-F1', fmt: 'pct' },
      { key: 'ROC-AUC', label: 'ROC-AUC', fmt: 'dec' },
      { key: 'TP', label: 'TP', fmt: 'int' },
      { key: 'TN', label: 'TN', fmt: 'int' },
      { key: 'FP', label: 'FP', fmt: 'int' },
      { key: 'FN', label: 'FN', fmt: 'int' },
    ],
  },
  {
    key: 'comparison_mlp3_vs_knn',
    label: 'MLP-3 vs KNN',
    desc: 'Validation & Test comparison of the 3-hidden-neuron MLP against existing models.',
    defaultSort: 'macro_f1',
    columns: [
      { key: 'model', label: 'Model' },
      { key: 'split', label: 'Split' },
      { key: 'preprocessing', label: 'Preproc' },
      { key: 'accuracy', label: 'Accuracy', fmt: 'pct' },
      { key: 'f1_c1', label: 'F1 (C1)', fmt: 'pct' },
      { key: 'macro_f1', label: 'Macro-F1', fmt: 'pct' },
      { key: 'roc_auc', label: 'ROC-AUC', fmt: 'dec' },
      { key: 'cm_tn_fp_fn_tp', label: 'CM [[TN,FP],[FN,TP]]' },
    ],
  },
  {
    key: 'baselines_36',
    label: '36 Preprocessing Combos',
    desc: 'All M (3) × E (3) × S (4) preprocessing baselines evaluated on both KNN and FF.',
    defaultSort: 'knn_val_f1',
    columns: [
      { key: 'exp_id', label: 'Pipeline' },
      { key: 'n_features', label: 'Feats', fmt: 'int' },
      { key: 'n_train_used', label: 'Train n', fmt: 'int' },
      { key: 'knn_k', label: 'KNN K', fmt: 'int' },
      { key: 'knn_metric', label: 'Metric' },
      { key: 'knn_val_accuracy', label: 'KNN Acc', fmt: 'pct' },
      { key: 'knn_val_f1', label: 'KNN F1', fmt: 'pct' },
      { key: 'ff_val_accuracy', label: 'FF Acc', fmt: 'pct' },
      { key: 'ff_val_f1', label: 'FF F1', fmt: 'pct' },
      { key: 'ff_val_roc_auc', label: 'FF AUC', fmt: 'dec' },
    ],
  },
  {
    key: 'knn_cv_20',
    label: '20 KNN (5-Fold CV)',
    desc: 'Stratified 5-fold CV results across K=1..19 (odd) × Euclidean/Manhattan on M3_E3_S2.',
    defaultSort: 'mean_f1_class_1',
    columns: [
      { key: 'config_id', label: 'Config' },
      { key: 'distance', label: 'Metric' },
      { key: 'k', label: 'K', fmt: 'int' },
      { key: 'mean_accuracy', label: 'CV Acc', fmt: 'pct' },
      { key: 'mean_f1_class_1', label: 'CV F1 (C1)', fmt: 'pct' },
      { key: 'std_f1_class_1', label: '± Std', fmt: 'dec' },
      { key: 'mean_macro_f1', label: 'Macro-F1', fmt: 'pct' },
      { key: 'mean_roc_auc', label: 'ROC-AUC', fmt: 'dec' },
    ],
  },
  {
    key: 'knn_val_20',
    label: '20 KNN (Val)',
    desc: 'Single validation-set results across K=1..19 (odd) × Euclidean/Manhattan on M3_E3_S2.',
    defaultSort: 'f1_class_1',
    columns: [
      { key: 'config_id', label: 'Config' },
      { key: 'distance', label: 'Metric' },
      { key: 'k', label: 'K', fmt: 'int' },
      { key: 'accuracy', label: 'Accuracy', fmt: 'pct' },
      { key: 'f1_class_1', label: 'F1 (C1)', fmt: 'pct' },
      { key: 'macro_f1', label: 'Macro-F1', fmt: 'pct' },
      { key: 'roc_auc', label: 'ROC-AUC', fmt: 'dec' },
      { key: 'confusion_matrix', label: 'Confusion Matrix' },
    ],
  },
  {
    key: 'ff_84',
    label: '84 Single-Layer FF',
    desc: '7 activations × 4 learning rates × 3 epoch counts on M1_E3_S3.',
    defaultSort: 'val_f1',
    columns: [
      { key: 'config_id', label: 'Config' },
      { key: 'activation', label: 'Activation' },
      { key: 'lr', label: 'LR' },
      { key: 'epochs', label: 'Epochs', fmt: 'int' },
      { key: 'val_accuracy', label: 'Accuracy', fmt: 'pct' },
      { key: 'f1_class_1', label: 'F1 (C1)', fmt: 'pct' },
      { key: 'macro_f1', label: 'Macro-F1', fmt: 'pct' },
      { key: 'val_roc_auc', label: 'AUC', fmt: 'dec' },
      { key: 'convergence_status', label: 'Status' },
    ],
  },
  {
    key: 'mlp3_64',
    label: '64 MLP (3-Hidden)',
    desc: '4 hidden activations × 4 learning rates × 4 epoch counts on M1_E3_S3.',
    defaultSort: 'val_f1_c1',
    columns: [
      { key: 'config_id', label: 'Config' },
      { key: 'hidden_activation', label: 'Activation' },
      { key: 'lr', label: 'LR' },
      { key: 'epochs', label: 'Epochs', fmt: 'int' },
      { key: 'final_train_bce_loss', label: 'Train BCE', fmt: 'dec' },
      { key: 'val_accuracy', label: 'Accuracy', fmt: 'pct' },
      { key: 'val_f1_c1', label: 'F1 (C1)', fmt: 'pct' },
      { key: 'val_macro_f1', label: 'Macro-F1', fmt: 'pct' },
      { key: 'val_roc_auc', label: 'ROC-AUC', fmt: 'dec' },
    ],
  },
];

function fmtVal(val: any, fmt?: 'pct' | 'dec' | 'int') {
  if (val === null || val === undefined || val === '') return '—';
  if (fmt === 'pct' && typeof val === 'number') return `${(val * 100).toFixed(1)}%`;
  if (fmt === 'dec' && typeof val === 'number') return val.toFixed(4);
  if (fmt === 'int' && typeof val === 'number') return String(Math.round(val));
  return String(val);
}

export const ExplorerTab: React.FC<{ experiments: ExperimentsPayload }> = ({ experiments }) => {
  const [activeKey, setActiveKey] = useState<TableKey>('final_test_table');
  const [query, setQuery] = useState('');
  const [sortCol, setSortCol] = useState<string>('Accuracy');
  const [sortDesc, setSortDesc] = useState(true);

  const def = TABLES.find((t) => t.key === activeKey)!;

  const switchTable = (t: TableDef) => {
    setActiveKey(t.key);
    setSortCol(t.defaultSort);
    setSortDesc(true);
    setQuery('');
  };

  const rows = useMemo(() => {
    const raw = experiments[activeKey] || [];
    const q = query.trim().toLowerCase();
    const filtered = q
      ? raw.filter((r) =>
          def.columns.some((c) => String(r[c.key] ?? '').toLowerCase().includes(q))
        )
      : raw;
    return [...filtered].sort((a, b) => {
      const av = a[sortCol];
      const bv = b[sortCol];
      if (av === null || av === undefined) return 1;
      if (bv === null || bv === undefined) return -1;
      if (typeof av === 'number' && typeof bv === 'number') {
        return sortDesc ? bv - av : av - bv;
      }
      return sortDesc
        ? String(bv).localeCompare(String(av))
        : String(av).localeCompare(String(bv));
    });
  }, [experiments, activeKey, query, sortCol, sortDesc, def.columns]);

  const handleSort = (colKey: string) => {
    if (sortCol === colKey) setSortDesc(!sortDesc);
    else {
      setSortCol(colKey);
      setSortDesc(true);
    }
  };

  return (
    <div className="stack-16">
      <div className="card">
        <div className="card-head" style={{ flexWrap: 'wrap' }}>
          <div>
            <h2 className="card-title">Precomputed Colab Experiments</h2>
            <p className="card-sub">{def.desc}</p>
          </div>
          <div style={{ position: 'relative', minWidth: 220 }}>
            <Search
              size={14}
              style={{
                position: 'absolute',
                left: 10,
                top: '50%',
                transform: 'translateY(-50%)',
                color: 'var(--text-dim)',
              }}
            />
            <input
              type="text"
              placeholder="Filter rows..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              style={{
                width: '100%',
                background: 'var(--surface-2)',
                border: '1px solid var(--border)',
                borderRadius: 7,
                padding: '6px 10px 6px 30px',
                fontSize: 12.5,
                outline: 'none',
              }}
            />
          </div>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 14 }}>
          {TABLES.map((t) => (
            <button
              key={t.key}
              type="button"
              className={`btn btn-sm ${activeKey === t.key ? 'btn-primary' : ''}`}
              onClick={() => switchTable(t)}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                {def.columns.map((c) => (
                  <th key={c.key} onClick={() => handleSort(c.key)}>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                      {c.label}
                      <ArrowUpDown size={11} style={{ opacity: sortCol === c.key ? 1 : 0.35 }} />
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, idx) => (
                <tr key={idx}>
                  {def.columns.map((c) => (
                    <td
                      key={c.key}
                      className={c.fmt ? 'mono' : ''}
                      style={
                        c.key === 'convergence_status'
                          ? {
                              color:
                                r[c.key] === 'diverged_overflow'
                                  ? 'var(--bad)'
                                  : r[c.key] === 'converged'
                                    ? 'var(--good)'
                                    : 'var(--text-muted)',
                            }
                          : undefined
                      }
                    >
                      {fmtVal(r[c.key], c.fmt)}
                    </td>
                  ))}
                </tr>
              ))}
              {rows.length === 0 && (
                <tr>
                  <td colSpan={def.columns.length} style={{ textAlign: 'center', color: 'var(--text-dim)', padding: 20 }}>
                    No matching rows.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <div style={{ fontSize: 11.5, color: 'var(--text-dim)', marginTop: 8 }}>
          Showing {rows.length} of {(experiments[activeKey] || []).length} records · Click any column header to sort.
        </div>
      </div>
    </div>
  );
};
