import React, { useState, useRef } from 'react';
import { Upload, X, FileJson, CheckCircle2, AlertTriangle, Copy, Check, Trash2, Download } from 'lucide-react';
import type { DatasetPayload, RunResult, SavedModelEntry } from '../ml/types';
import { parseImportedModelsJson, downloadJson, type ImportedModelResult } from '../ml/engine';

const PYTHON_SNIPPET = `# Export any pre-trained Titanic model from Python / Colab to Titanic ML Studio JSON
import json

# Example 1: Export a trained KNN checkpoint
knn_checkpoint = {
    "key": "my_custom_knn",
    "config": {
        "config_id": "KNN_manhattan_K09",
        "preprocessing_id": "M3_E3_S2",
        "distance": "manhattan",
        "k": 9,
        "n_train": len(X_train),
    },
    "preprocessing": {
        "missing_value": {"method": "M3"},  # or M1/M2 with num_fill & cat_fill
        "encoding": {"method": "E3", "categories": {"Sex": ["female","male"], "Embarked": ["C","Q","S"]}, "feature_names": feature_names},
        "scaling": {"method": "S2", "mean": mean.tolist(), "std": std.tolist(), "scale": scale.tolist()},
        "feature_names": feature_names,
    },
    "weights": {
        "X_train": X_train_scaled.tolist(),
        "y_train": y_train.tolist(),
        "k": [9],
        "metric": ["manhattan"],
    },
}

# Example 2: Export a trained 1-hidden-layer MLP checkpoint
mlp_checkpoint = {
    "key": "my_custom_mlp",
    "config": {
        "config_id": "MLP3_relu_LR0.5_EP300",
        "preprocessing_id": "M1_E3_S3",
        "hidden_activation": "relu",
        "lr": 0.5, "epochs": 300, "threshold": 0.5,
    },
    "preprocessing": preproc_dict,
    "weights": {
        "W1": W1.tolist(), "b1": b1.tolist(),
        "W2": W2.tolist(), "b2": [float(b2)],
        "loss_history": loss_history,
    },
}

# Save single model OR a bundle {"models": {"m1": ..., "m2": ...}}
with open("my_pretrained_model.json", "w") as f:
    json.dump(knn_checkpoint, f, indent=2)`;

function fmtPct(v: number | null | undefined): string {
  return v == null ? '—' : `${(v * 100).toFixed(1)}%`;
}

interface Props {
  open: boolean;
  onClose: () => void;
  dataset: DatasetPayload;
  targetSlot: 'a' | 'b' | null;
  importedModels: Record<string, SavedModelEntry>;
  onSaveImported: (entries: SavedModelEntry[]) => void;
  onDeleteImported: (key: string) => void;
  onLoadToSlot: (slot: 'a' | 'b', key: string) => void;
  modelA: RunResult | null;
  modelB: RunResult | null;
}

export const ImportModal: React.FC<Props> = ({
  open, onClose, dataset, targetSlot, importedModels, onSaveImported, onDeleteImported, onLoadToSlot, modelA, modelB,
}) => {
  const [tab, setTab] = useState<'upload' | 'library' | 'export' | 'python'>('upload');
  const [drag, setDrag] = useState(false);
  const [pasteText, setPasteText] = useState('');
  const [result, setResult] = useState<({ ok: true; models: ImportedModelResult[]; warnings: string[] } | { ok: false; error: string }) | null>(null);
  const [copied, setCopied] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  if (!open) return null;

  const processText = (text: string) => {
    setResult(parseImportedModelsJson(text, dataset));
  };

  const handleFile = (file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => processText(String(reader.result || ''));
    reader.readAsText(file);
  };

  const handleImportAll = (assignSlot: 'a' | 'b' | null) => {
    if (!result || !result.ok) return;
    onSaveImported(result.models.map((m) => m.entry));
    if (assignSlot && result.models[0]) {
      onLoadToSlot(assignSlot, result.models[0].entry.key);
      onClose();
    }
  };

  const copySnippet = () => {
    navigator.clipboard?.writeText(PYTHON_SNIPPET);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const importedList = Object.entries(importedModels || {});

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="card-head" style={{ marginBottom: 14 }}>
          <div>
            <h2 className="card-title" style={{ fontSize: 16 }}>
              <Upload size={17} color="var(--model-a)" />
              Import / Export Pre-Trained Models
            </h2>
            <p className="card-sub">
              Load your own pre-trained JSON checkpoints (KNN, Single-Layer FF, MLP, or full <span className="mono">saved_models.json</span> bundle). Saved in your browser!
            </p>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Close">
            <X size={14} />
          </button>
        </div>

        <div className="segmented" style={{ marginBottom: 14 }}>
          <button type="button" className={`seg-btn ${tab === 'upload' ? 'active' : ''}`} onClick={() => setTab('upload')}>
            <FileJson size={13} /> Upload / Paste JSON
          </button>
          <button type="button" className={`seg-btn ${tab === 'library' ? 'active' : ''}`} onClick={() => setTab('library')}>
            Library ({importedList.length})
          </button>
          <button type="button" className={`seg-btn ${tab === 'export' ? 'active' : ''}`} onClick={() => setTab('export')}>
            <Download size={13} /> Export Current
          </button>
          <button type="button" className={`seg-btn ${tab === 'python' ? 'active' : ''}`} onClick={() => setTab('python')}>
            Colab / Python Snippet
          </button>
        </div>

        {tab === 'upload' && (
          <div className="stack-12">
            <div
              className={`dropzone ${drag ? 'drag' : ''}`}
              onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => { e.preventDefault(); setDrag(false); handleFile(e.dataTransfer.files?.[0]); }}
              onClick={() => fileRef.current?.click()}
            >
              <input
                ref={fileRef}
                type="file"
                accept=".json,application/json"
                style={{ display: 'none' }}
                onChange={(e) => handleFile(e.target.files?.[0])}
              />
              <Upload size={26} color="var(--model-a)" style={{ marginBottom: 6 }} />
              <div style={{ fontWeight: 600, fontSize: 13.5 }}>Drop a pre-trained <span className="mono">.json</span> model file here, or click to browse</div>
              <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 4 }}>
                Supports single checkpoints (<span className="mono">{'{ preprocessing, weights }'}</span>) or bundles (<span className="mono">{'{ models: { ... } }'}</span>)
              </div>
            </div>

            <div className="field">
              <label>
                <span>Or paste JSON directly</span>
                <button type="button" className="btn btn-xs" onClick={() => processText(pasteText)} disabled={!pasteText.trim()}>
                  Validate JSON
                </button>
              </label>
              <textarea
                rows={4}
                className="mono"
                style={{ fontSize: 11.5, resize: 'vertical' }}
                placeholder='{"key": "my_model", "config": {...}, "preprocessing": {...}, "weights": {...}}'
                value={pasteText}
                onChange={(e) => setPasteText(e.target.value)}
              />
            </div>

            {result && !result.ok && (
              <div className="note-box bad">
                <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
                <div><strong>Import failed:</strong> {result.error}</div>
              </div>
            )}

            {result?.ok && (
              <div className="stack-12">
                <div className="note-box good">
                  <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 1 }} />
                  <div>
                    Validated <strong>{result.models.length}</strong> pre-trained checkpoint{result.models.length > 1 ? 's' : ''} against the Titanic dataset!
                    {result.warnings.length > 0 && (
                      <div style={{ fontSize: 11, color: '#fde68a', marginTop: 4 }}>Skipped: {result.warnings.join(' · ')}</div>
                    )}
                  </div>
                </div>

                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Key</th><th>Type</th><th>Preproc</th><th>Val F1</th><th>Test Acc</th><th>Test F1</th><th>Test AUC</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.models.map((m) => (
                        <tr key={m.key}>
                          <td className="mono"><strong>{m.key}</strong></td>
                          <td><span className="pill">{m.kind}</span></td>
                          <td className="mono">{m.evaluated.preprocId}</td>
                          <td className="mono">{fmtPct(m.evaluated.valMetrics.f1_c1)}</td>
                          <td className="mono">{fmtPct(m.evaluated.testMetrics.accuracy)}</td>
                          <td className="mono" style={{ color: 'var(--good)' }}>{fmtPct(m.evaluated.testMetrics.f1_c1)}</td>
                          <td className="mono">{m.evaluated.testMetrics.roc_auc != null ? m.evaluated.testMetrics.roc_auc.toFixed(4) : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, justifyContent: 'flex-end' }}>
                  <button type="button" className="btn" onClick={() => { handleImportAll(null); setTab('library'); }}>
                    Save All to Library
                  </button>
                  <button type="button" className="btn btn-a" onClick={() => handleImportAll('a')}>
                    Save &amp; Load {result.models[0].key} → Model A
                  </button>
                  <button type="button" className="btn btn-b" onClick={() => handleImportAll('b')}>
                    Save &amp; Load {result.models[0].key} → Model B
                  </button>
                  {targetSlot && (
                    <button type="button" className="btn btn-primary" onClick={() => handleImportAll(targetSlot)}>
                      Use in Model {targetSlot.toUpperCase()}
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {tab === 'library' && (
          <div className="stack-12">
            {importedList.length === 0 ? (
              <div className="note-box">
                No custom models imported yet. Upload a <span className="mono">.json</span> checkpoint in the Upload tab or export one from Compare &amp; Verdict.
              </div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr><th>Checkpoint Key</th><th>Family</th><th>Preproc</th><th>Actions</th></tr>
                  </thead>
                  <tbody>
                    {importedList.map(([key, entry]) => (
                      <tr key={key}>
                        <td className="mono"><strong>{key}</strong></td>
                        <td><span className="pill">{entry.weights?.X_train ? 'knn' : entry.weights?.W1 ? 'mlp' : 'single_ff'}</span></td>
                        <td className="mono">{entry.config?.preprocessing_id || `${entry.preprocessing?.missing_value?.method}_${entry.preprocessing?.encoding?.method}_${entry.preprocessing?.scaling?.method}`}</td>
                        <td>
                          <div style={{ display: 'flex', gap: 6 }}>
                            <button type="button" className="btn btn-xs btn-a" onClick={() => { onLoadToSlot('a', key); onClose(); }}>→ A</button>
                            <button type="button" className="btn btn-xs btn-b" onClick={() => { onLoadToSlot('b', key); onClose(); }}>→ B</button>
                            <button type="button" className="btn btn-xs" onClick={() => downloadJson(`${key}.json`, entry)} title="Download JSON">
                              <Download size={11} />
                            </button>
                            <button type="button" className="btn btn-xs btn-danger" onClick={() => onDeleteImported(key)} title="Remove">
                              <Trash2 size={11} />
                            </button>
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

        {tab === 'export' && (
          <div className="stack-12">
            <div className="note-box">
              Export your currently configured Model A or Model B (exact preprocessing stats + learned weights / training vectors) as a reusable JSON checkpoint you can re-import anytime.
            </div>
            <div className="grid-2">
              {modelA && (
                <div className="card accent-a">
                  <div style={{ fontWeight: 600, marginBottom: 4 }}>{modelA.label}</div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 10 }}>{modelA.subtitle}</div>
                  <button type="button" className="btn btn-a btn-sm" onClick={() => downloadJson(`${modelA.exportPayload.key}.json`, modelA.exportPayload)}>
                    <Download size={13} /> Export Model A (.json)
                  </button>
                </div>
              )}
              {modelB && (
                <div className="card accent-b">
                  <div style={{ fontWeight: 600, marginBottom: 4 }}>{modelB.label}</div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 10 }}>{modelB.subtitle}</div>
                  <button type="button" className="btn btn-b btn-sm" onClick={() => downloadJson(`${modelB.exportPayload.key}.json`, modelB.exportPayload)}>
                    <Download size={13} /> Export Model B (.json)
                  </button>
                </div>
              )}
            </div>
            {modelA && modelB && (
              <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => downloadJson('titanic_model_bundle.json', {
                    models: {
                      [modelA.exportPayload.key]: modelA.exportPayload,
                      [modelB.exportPayload.key]: modelB.exportPayload,
                    },
                  })}
                >
                  <Download size={13} /> Export Both as Bundle (.json)
                </button>
              </div>
            )}
          </div>
        )}

        {tab === 'python' && (
          <div className="stack-12">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                Run this in Colab/Jupyter to export any pre-trained KNN, Single-Layer FF, or MLP checkpoint:
              </span>
              <button type="button" className="btn btn-sm" onClick={copySnippet}>
                {copied ? <><Check size={12} /> Copied!</> : <><Copy size={12} /> Copy Python</>}
              </button>
            </div>
            <div className="code-box">{PYTHON_SNIPPET}</div>
          </div>
        )}
      </div>
    </div>
  );
};
