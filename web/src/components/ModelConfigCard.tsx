import React from 'react';
import { Link2 } from 'lucide-react';
import {
  EncodingMethod,
  KnnConfig,
  MissingMethod,
  MlpActivation,
  NeuralConfig,
  PreprocConfig,
  ScalingMethod,
  SingleUnitActivation,
} from '../ml/types';

const MISSING_OPTS: Array<{ id: MissingMethod; label: string }> = [
  { id: 'M1', label: 'M1 — Mean / Mode' },
  { id: 'M2', label: 'M2 — Median / Mode' },
  { id: 'M3', label: 'M3 — Drop Incomplete' },
];
const ENCODING_OPTS: Array<{ id: EncodingMethod; label: string }> = [
  { id: 'E1', label: 'E1 — One-Hot All' },
  { id: 'E2', label: 'E2 — Label Encode' },
  { id: 'E3', label: 'E3 — Mixed (Ordinal Pclass)' },
];
const SCALING_OPTS: Array<{ id: ScalingMethod; label: string }> = [
  { id: 'S1', label: 'S1 — Min-Max [0, 1]' },
  { id: 'S2', label: 'S2 — Z-Score' },
  { id: 'S3', label: 'S3 — Robust (Median/IQR)' },
  { id: 'S4', label: 'S4 — Row L2 Norm' },
];

const PreprocFields: React.FC<{
  value: PreprocConfig;
  onChange: (next: PreprocConfig) => void;
  rightAction?: React.ReactNode;
}> = ({ value, onChange, rightAction }) => (
  <>
    <div className="section-divider">
      <span>Preprocessing Pipeline</span>
      {rightAction}
    </div>
    <div className="form-grid-3">
      <div className="field">
        <label>Missing</label>
        <select
          value={value.missing}
          onChange={(e) => onChange({ ...value, missing: e.target.value as MissingMethod })}
        >
          {MISSING_OPTS.map((o) => (
            <option key={o.id} value={o.id}>
              {o.label}
            </option>
          ))}
        </select>
      </div>
      <div className="field">
        <label>Encoding</label>
        <select
          value={value.encoding}
          onChange={(e) => onChange({ ...value, encoding: e.target.value as EncodingMethod })}
        >
          {ENCODING_OPTS.map((o) => (
            <option key={o.id} value={o.id}>
              {o.label}
            </option>
          ))}
        </select>
      </div>
      <div className="field">
        <label>Scaling</label>
        <select
          value={value.scaling}
          onChange={(e) => onChange({ ...value, scaling: e.target.value as ScalingMethod })}
        >
          {SCALING_OPTS.map((o) => (
            <option key={o.id} value={o.id}>
              {o.label}
            </option>
          ))}
        </select>
      </div>
    </div>
  </>
);

export const KnnConfigCard: React.FC<{
  mode: 'live' | 'saved';
  savedKey: string;
  onSavedKeyChange: (k: string) => void;
  config: KnnConfig;
  onChange: (cfg: KnnConfig) => void;
  runtimeMs?: number;
  subtitle?: string;
}> = ({ mode, savedKey, onSavedKeyChange, config, onChange, runtimeMs, subtitle }) => (
  <div className="card accent-a">
    <div className="card-head">
      <div>
        <h2 className="card-title">
          <span className="dot a" />
          Model A — K-Nearest Neighbors
        </h2>
        <p className="card-sub">{subtitle || 'From-scratch distance voting with nearest-neighbor tie-break'}</p>
      </div>
      {runtimeMs !== undefined && (
        <span className="pill a mono">{runtimeMs.toFixed(0)} ms</span>
      )}
    </div>

    {mode === 'saved' ? (
      <div className="form-grid">
        <div className="field full">
          <label>Saved Checkpoint</label>
          <select value={savedKey} onChange={(e) => onSavedKeyChange(e.target.value)}>
            <option value="best_knn_cv">best_knn_cv — 5-Fold CV Winner (K=11, Manhattan, M3_E3_S2)</option>
            <option value="best_knn_val">best_knn_val — Validation Winner (K=3, Manhattan, M3_E3_S2)</option>
          </select>
        </div>
        <div className="field full">
          <div className="note-box">
            Loaded directly from the exported Python checkpoint (<span className="mono">model.npz</span> → JSON).
            Exact 6-decimal parity with your Colab notebook.
          </div>
        </div>
      </div>
    ) : (
      <>
        <div className="form-grid">
          <div className="field">
            <label>
              <span>Neighbors (K)</span>
              <span className="mono" style={{ color: 'var(--model-a)' }}>K = {config.k}</span>
            </label>
            <input
              type="range"
              min={1}
              max={25}
              step={2}
              value={config.k}
              onChange={(e) => onChange({ ...config, k: Number(e.target.value) })}
            />
          </div>
          <div className="field">
            <label>Distance Metric</label>
            <select
              value={config.metric}
              onChange={(e) =>
                onChange({ ...config, metric: e.target.value as 'euclidean' | 'manhattan' })
              }
            >
              <option value="manhattan">Manhattan (L1)</option>
              <option value="euclidean">Euclidean (L2)</option>
            </select>
          </div>
        </div>
        <PreprocFields
          value={config.preproc}
          onChange={(preproc) => onChange({ ...config, preproc })}
        />
      </>
    )}
  </div>
);

export const NeuralConfigCard: React.FC<{
  mode: 'live' | 'saved';
  savedKey: string;
  onSavedKeyChange: (k: string) => void;
  config: NeuralConfig;
  onChange: (cfg: NeuralConfig) => void;
  onSyncPreproc: () => void;
  runtimeMs?: number;
  subtitle?: string;
}> = ({ mode, savedKey, onSavedKeyChange, config, onChange, onSyncPreproc, runtimeMs, subtitle }) => (
  <div className="card accent-b">
    <div className="card-head">
      <div>
        <h2 className="card-title">
          <span className="dot b" />
          Model B — Neural Network
        </h2>
        <p className="card-sub">{subtitle || 'From-scratch Feedforward / MLP trained with batch gradient descent'}</p>
      </div>
      {runtimeMs !== undefined && (
        <span className="pill b mono">{runtimeMs.toFixed(0)} ms</span>
      )}
    </div>

    {mode === 'saved' ? (
      <div className="form-grid">
        <div className="field full">
          <label>Saved Checkpoint</label>
          <select value={savedKey} onChange={(e) => onSavedKeyChange(e.target.value)}>
            <option value="best_mlp_3hidden">best_mlp_3hidden — 3-Hidden MLP (ReLU, LR=0.5, EP=300, M1_E3_S3)</option>
            <option value="best_feedforward">best_feedforward — 0-Hidden Single-Layer (Leaky ReLU, LR=0.1, EP=100)</option>
            <option value="baseline_sigmoid_ff">baseline_sigmoid_ff — Baseline 0-Hidden Sigmoid (BCE, M1_E3_S3)</option>
          </select>
        </div>
        <div className="field full">
          <div className="note-box">
            Loaded directly from your trained Colab weights (<span className="mono">W1, b1, W2, b2</span> or{' '}
            <span className="mono">w, b</span>) and preprocessing statistics.
          </div>
        </div>
      </div>
    ) : (
      <>
        <div className="form-grid">
          <div className="field">
            <label>Architecture</label>
            <select
              value={config.variant}
              onChange={(e) =>
                onChange({ ...config, variant: e.target.value as 'mlp3' | 'single' })
              }
            >
              <option value="mlp3">1-Hidden-Layer MLP (BCE)</option>
              <option value="single">0-Hidden Single-Layer FF</option>
            </select>
          </div>
          {config.variant === 'mlp3' ? (
            <div className="field">
              <label>Hidden Activation</label>
              <select
                value={config.mlpActivation}
                onChange={(e) =>
                  onChange({ ...config, mlpActivation: e.target.value as MlpActivation })
                }
              >
                <option value="relu">ReLU</option>
                <option value="tanh">Tanh</option>
                <option value="sigmoid">Sigmoid</option>
                <option value="leaky_relu">Leaky ReLU (0.01)</option>
              </select>
            </div>
          ) : (
            <div className="field">
              <label>Activation</label>
              <select
                value={config.singleActivation}
                onChange={(e) =>
                  onChange({ ...config, singleActivation: e.target.value as SingleUnitActivation })
                }
              >
                {(['Step', 'Sigmoid', 'Tanh', 'Linear', 'ReLU', 'Leaky ReLU', 'Softsign'] as SingleUnitActivation[]).map(
                  (a) => (
                    <option key={a} value={a}>
                      {a}
                    </option>
                  )
                )}
              </select>
            </div>
          )}

          <div className="field">
            <label>
              <span>Learning Rate</span>
              <span className="mono" style={{ color: 'var(--model-b)' }}>{config.lr}</span>
            </label>
            <select
              value={config.lr}
              onChange={(e) => onChange({ ...config, lr: Number(e.target.value) })}
            >
              {[0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label>
              <span>Epochs</span>
              <span className="mono" style={{ color: 'var(--model-b)' }}>{config.epochs}</span>
            </label>
            <select
              value={config.epochs}
              onChange={(e) => onChange({ ...config, epochs: Number(e.target.value) })}
            >
              {[100, 200, 300, 500, 1000, 2000].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </div>

          {config.variant === 'mlp3' && (
            <div className="field b-range">
              <label>
                <span>Hidden Neurons</span>
                <span className="mono" style={{ color: 'var(--model-b)' }}>{config.hiddenNeurons}</span>
              </label>
              <input
                type="range"
                min={1}
                max={8}
                step={1}
                value={config.hiddenNeurons}
                onChange={(e) => onChange({ ...config, hiddenNeurons: Number(e.target.value) })}
              />
            </div>
          )}

          <div className="field b-range">
            <label>
              <span>Threshold</span>
              <span className="mono" style={{ color: 'var(--model-b)' }}>{config.threshold.toFixed(2)}</span>
            </label>
            <input
              type="range"
              min={0.2}
              max={0.8}
              step={0.05}
              value={config.threshold}
              onChange={(e) => onChange({ ...config, threshold: Number(e.target.value) })}
            />
          </div>

          <div className="field">
            <label>Random Seed</label>
            <input
              type="number"
              value={config.seed}
              onChange={(e) => onChange({ ...config, seed: Number(e.target.value) || 0 })}
            />
          </div>
        </div>
        <PreprocFields
          value={config.preproc}
          onChange={(preproc) => onChange({ ...config, preproc })}
          rightAction={
            <button
              type="button"
              className="btn btn-sm"
              onClick={onSyncPreproc}
              title="Copy Model A preprocessing to Model B"
            >
              <Link2 size={12} /> Copy from A
            </button>
          }
        />
      </>
    )}
  </div>
);
