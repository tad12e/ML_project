import React from 'react';
import { Archive, Cpu, Link2 } from 'lucide-react';
import {
  EncodingMethod,
  KnnConfig,
  KSelectionMethod,
  MissingMethod,
  MlpActivation,
  NeuralConfig,
  PreprocConfig,
  ScalingMethod,
  SingleUnitActivation,
} from '../ml/types';

export type ModelFamily = 'knn' | 'neural';

export interface SlotState {
  family: ModelFamily;
  savedPreset: string | null; // null means custom live-trained config
  knn: KnnConfig;
  neural: NeuralConfig;
}

export const SAVED_PRESET_DEFS: Record<
  string,
  {
    label: string;
    short: string;
    family: ModelFamily;
    knn?: Partial<KnnConfig>;
    neural?: Partial<NeuralConfig>;
  }
> = {
  best_knn_cv: {
    label: 'best_knn_cv (5-Fold CV Winner)',
    short: 'K=11 · Manhattan · M3_E3_S2',
    family: 'knn',
    knn: { k: 11, metric: 'manhattan', preproc: { missing: 'M3', encoding: 'E3', scaling: 'S2' } },
  },
  best_knn_val: {
    label: 'best_knn_val (Val Winner)',
    short: 'K=3 · Manhattan · M3_E3_S2',
    family: 'knn',
    knn: { k: 3, metric: 'manhattan', preproc: { missing: 'M3', encoding: 'E3', scaling: 'S2' } },
  },
  best_mlp_3hidden: {
    label: 'best_mlp_3hidden (3-Hidden MLP)',
    short: 'ReLU · LR=0.5 · EP=300 · M1_E3_S3',
    family: 'neural',
    neural: {
      variant: 'mlp3',
      hiddenNeurons: 3,
      mlpActivation: 'relu',
      lr: 0.5,
      epochs: 300,
      threshold: 0.5,
      seed: 42,
      preproc: { missing: 'M1', encoding: 'E3', scaling: 'S3' },
    },
  },
  best_feedforward: {
    label: 'best_feedforward (0-Hidden FF)',
    short: 'Leaky ReLU · LR=0.1 · EP=100 · M1_E3_S3',
    family: 'neural',
    neural: {
      variant: 'single',
      singleActivation: 'Leaky ReLU',
      lr: 0.1,
      epochs: 100,
      threshold: 0.5,
      seed: 42,
      preproc: { missing: 'M1', encoding: 'E3', scaling: 'S3' },
    },
  },
  baseline_sigmoid_ff: {
    label: 'baseline_sigmoid_ff (0-Hidden Sigmoid)',
    short: 'Sigmoid · BCE · LR=0.5 · EP=100 · M1_E3_S3',
    family: 'neural',
    neural: {
      variant: 'single',
      singleActivation: 'Sigmoid',
      lr: 0.5,
      epochs: 100,
      threshold: 0.5,
      seed: 42,
      preproc: { missing: 'M1', encoding: 'E3', scaling: 'S3' },
    },
  },
};

const MISSING_OPTS: Array<{ id: MissingMethod; label: string; hint: string }> = [
  { id: 'M1', label: 'M1 — Mean / Mode', hint: 'Fill numeric with mean, categorical with mode' },
  { id: 'M2', label: 'M2 — Median / Mode', hint: 'Fill numeric with median, categorical with mode' },
  { id: 'M3', label: 'M3 — Drop Incomplete', hint: 'Drop rows with any missing feature' },
];
const ENCODING_OPTS: Array<{ id: EncodingMethod; label: string; hint: string }> = [
  { id: 'E1', label: 'E1 — One-Hot All (12 feat)', hint: 'Binary 0/1 columns for Sex, Embarked & Pclass' },
  { id: 'E2', label: 'E2 — Label Encode (7 feat)', hint: 'Single integer per category' },
  { id: 'E3', label: 'E3 — Mixed / Ordinal Pclass (10)', hint: 'Pclass as 1/2/3 + binary Sex & Embarked' },
];
const SCALING_OPTS: Array<{ id: ScalingMethod; label: string; hint: string }> = [
  { id: 'S1', label: 'S1 — Min-Max [0, 1]', hint: 'Rescale each feature to [0, 1]' },
  { id: 'S2', label: 'S2 — Z-Score', hint: 'Zero mean, unit standard deviation' },
  { id: 'S3', label: 'S3 — Robust (Median/IQR)', hint: 'Subtract median, divide by IQR' },
  { id: 'S4', label: 'S4 — Row L2 Norm', hint: 'Normalize each passenger vector to unit length' },
];

export function applyPresetToSlot(prev: SlotState, presetKey: string): SlotState {
  const def = SAVED_PRESET_DEFS[presetKey];
  if (!def) return prev;
  return {
    family: def.family,
    savedPreset: presetKey,
    knn: def.knn ? { ...prev.knn, ...def.knn, preproc: { ...prev.knn.preproc, ...def.knn.preproc } } : prev.knn,
    neural: def.neural
      ? { ...prev.neural, ...def.neural, preproc: { ...prev.neural.preproc, ...def.neural.preproc } }
      : prev.neural,
  };
}

export const ModelConfigCard: React.FC<{
  slotLabel: 'Model A' | 'Model B';
  accent: 'a' | 'b';
  state: SlotState;
  onChange: (next: SlotState) => void;
  onCopyPreproc?: () => void;
  copyFromLabel?: string;
  runtimeMs?: number;
  isDirty?: boolean;
  isSavedActive?: boolean;
  activeSubtitle?: string;
  resolvedK?: number;
}> = ({
  slotLabel,
  accent,
  state,
  onChange,
  onCopyPreproc,
  copyFromLabel,
  runtimeMs,
  isDirty,
  isSavedActive,
  activeSubtitle,
  resolvedK,
}) => {
  const currentPreproc: PreprocConfig = state.family === 'knn' ? state.knn.preproc : state.neural.preproc;

  const updatePreproc = (nextPreproc: PreprocConfig) => {
    if (state.family === 'knn') {
      onChange({ ...state, savedPreset: null, knn: { ...state.knn, preproc: nextPreproc } });
    } else {
      onChange({ ...state, savedPreset: null, neural: { ...state.neural, preproc: nextPreproc } });
    }
  };

  const updateKnn = (patch: Partial<KnnConfig>) => {
    onChange({ ...state, savedPreset: null, knn: { ...state.knn, ...patch } });
  };

  const updateNeural = (patch: Partial<NeuralConfig>) => {
    onChange({ ...state, savedPreset: null, neural: { ...state.neural, ...patch } });
  };

  const mHint = MISSING_OPTS.find((o) => o.id === currentPreproc.missing)?.hint;
  const eHint = ENCODING_OPTS.find((o) => o.id === currentPreproc.encoding)?.hint;
  const sHint = SCALING_OPTS.find((o) => o.id === currentPreproc.scaling)?.hint;

  return (
    <div className={`card accent-${accent}`}>
      <div className="card-head">
        <div>
          <h2 className="card-title">
            <span className={`dot ${accent}`} />
            {slotLabel} — {state.family === 'knn' ? 'K-Nearest Neighbors' : 'Neural Network'}
          </h2>
          <p className="card-sub">
            {activeSubtitle ||
              (state.family === 'knn'
                ? 'From-scratch distance voting with nearest-neighbor tie-break'
                : 'From-scratch Feedforward / MLP with batch gradient descent')}
          </p>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, justifyContent: 'flex-end' }}>
          {isSavedActive ? (
            <span className="pill good" title="Using exact exported Python weights (6-decimal Colab parity)">
              <Archive size={11} /> Saved checkpoint
            </span>
          ) : (
            <span className={`pill ${isDirty ? 'warn' : accent}`}>
              <Cpu size={11} /> {isDirty ? 'Pending retrain' : 'Live trained'}
            </span>
          )}
          {runtimeMs !== undefined && <span className={`pill ${accent} mono`}>{runtimeMs.toFixed(0)} ms</span>}
        </div>
      </div>

      {/* Model family toggle + Saved checkpoint preset picker */}
      <div className="form-grid" style={{ marginBottom: 4 }}>
        <div className="field">
          <label>Model Type</label>
          <select
            value={state.family}
            onChange={(e) => {
              const fam = e.target.value as ModelFamily;
              onChange({ ...state, family: fam, savedPreset: null });
            }}
          >
            <option value="knn">KNN (K-Nearest Neighbors)</option>
            <option value="neural">Neural Network (MLP / Feedforward)</option>
          </select>
        </div>
        <div className="field">
          <label>Load Saved Preset (exact Colab weights)</label>
          <select
            value={state.savedPreset || ''}
            onChange={(e) => {
              const val = e.target.value;
              if (!val) {
                onChange({ ...state, savedPreset: null });
              } else {
                onChange(applyPresetToSlot(state, val));
              }
            }}
          >
            <option value="">Custom live configuration</option>
            <optgroup label="KNN Checkpoints">
              <option value="best_knn_cv">best_knn_cv — K=11, Manhattan (M3_E3_S2)</option>
              <option value="best_knn_val">best_knn_val — K=3, Manhattan (M3_E3_S2)</option>
            </optgroup>
            <optgroup label="Neural Network Checkpoints">
              <option value="best_mlp_3hidden">best_mlp_3hidden — ReLU, LR=0.5, EP=300</option>
              <option value="best_feedforward">best_feedforward — 0-Hid Leaky ReLU, LR=0.1</option>
              <option value="baseline_sigmoid_ff">baseline_sigmoid_ff — 0-Hid Sigmoid (BCE)</option>
            </optgroup>
          </select>
        </div>
      </div>

      {/* Always-visible Model Hyperparameters */}
      <div className="section-divider">
        <span>{state.family === 'knn' ? 'KNN Settings' : 'Neural Network Settings'}</span>
        {isSavedActive && (
          <span style={{ fontSize: 10.5, color: 'var(--text-muted)', textTransform: 'none', letterSpacing: 0 }}>
            Change any knob below to run live
          </span>
        )}
      </div>

      {state.family === 'knn' ? (
        <div className="form-grid">
          <div className="field">
            <label>K Selection Method</label>
            <select
              value={state.knn.kMethod || 'manual'}
              onChange={(e) => updateKnn({ kMethod: e.target.value as KSelectionMethod })}
            >
              <option value="manual">Manual K (use slider)</option>
              <option value="val">Auto — Validation Set (K=1..19)</option>
              <option value="cv5">Auto — Stratified 5-Fold CV (K=1..19)</option>
            </select>
            <span className="field-hint">
              {(state.knn.kMethod || 'manual') === 'manual'
                ? 'Directly set K using the slider.'
                : (state.knn.kMethod || 'manual') === 'val'
                  ? 'Picks odd K with best single-validation F1.'
                  : 'Picks odd K with best mean 5-fold CV F1 (no leakage).'}
            </span>
          </div>
          <div className="field">
            <label>Distance Metric</label>
            <select
              value={state.knn.metric}
              onChange={(e) => updateKnn({ metric: e.target.value as 'euclidean' | 'manhattan' })}
            >
              <option value="manhattan">Manhattan (L1)</option>
              <option value="euclidean">Euclidean (L2)</option>
            </select>
          </div>
          <div className={`field full ${accent === 'b' ? 'b-range' : ''}`}>
            <label>
              <span>
                {(state.knn.kMethod || 'manual') === 'manual'
                  ? 'Neighbors (K)'
                  : `Neighbors (K) — Auto picked K = ${resolvedK ?? state.knn.k}`}
              </span>
              <span className="mono" style={{ color: `var(--model-${accent})` }}>
                K = {(state.knn.kMethod || 'manual') === 'manual' ? state.knn.k : resolvedK ?? state.knn.k}
              </span>
            </label>
            <input
              type="range"
              min={1}
              max={25}
              step={2}
              disabled={(state.knn.kMethod || 'manual') !== 'manual'}
              value={(state.knn.kMethod || 'manual') === 'manual' ? state.knn.k : resolvedK ?? state.knn.k}
              onChange={(e) => updateKnn({ k: Number(e.target.value), kMethod: 'manual' })}
              style={{ opacity: (state.knn.kMethod || 'manual') === 'manual' ? 1 : 0.45 }}
            />
          </div>
        </div>
      ) : (
        <div className="form-grid">
          <div className="field">
            <label>Architecture</label>
            <select
              value={state.neural.variant}
              onChange={(e) => updateNeural({ variant: e.target.value as 'mlp3' | 'single' })}
            >
              <option value="mlp3">1-Hidden-Layer MLP (BCE)</option>
              <option value="single">0-Hidden Single-Layer FF</option>
            </select>
          </div>

          {state.neural.variant === 'mlp3' ? (
            <div className="field">
              <label>Hidden Activation</label>
              <select
                value={state.neural.mlpActivation}
                onChange={(e) => updateNeural({ mlpActivation: e.target.value as MlpActivation })}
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
                value={state.neural.singleActivation}
                onChange={(e) =>
                  updateNeural({ singleActivation: e.target.value as SingleUnitActivation })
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
              <span className="mono" style={{ color: `var(--model-${accent})` }}>{state.neural.lr}</span>
            </label>
            <select
              value={state.neural.lr}
              onChange={(e) => updateNeural({ lr: Number(e.target.value) })}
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
              <span className="mono" style={{ color: `var(--model-${accent})` }}>{state.neural.epochs}</span>
            </label>
            <select
              value={state.neural.epochs}
              onChange={(e) => updateNeural({ epochs: Number(e.target.value) })}
            >
              {[100, 200, 300, 500, 1000, 2000].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </div>

          {state.neural.variant === 'mlp3' && (
            <div className={`field ${accent === 'b' ? 'b-range' : ''}`}>
              <label>
                <span>Hidden Neurons</span>
                <span className="mono" style={{ color: `var(--model-${accent})` }}>
                  {state.neural.hiddenNeurons}
                </span>
              </label>
              <input
                type="range"
                min={1}
                max={8}
                step={1}
                value={state.neural.hiddenNeurons}
                onChange={(e) => updateNeural({ hiddenNeurons: Number(e.target.value) })}
              />
            </div>
          )}

          <div className={`field ${accent === 'b' ? 'b-range' : ''}`}>
            <label>
              <span>Threshold</span>
              <span className="mono" style={{ color: `var(--model-${accent})` }}>
                {state.neural.threshold.toFixed(2)}
              </span>
            </label>
            <input
              type="range"
              min={0.2}
              max={0.8}
              step={0.05}
              value={state.neural.threshold}
              onChange={(e) => updateNeural({ threshold: Number(e.target.value) })}
            />
          </div>

          <div className="field">
            <label>Random Seed</label>
            <input
              type="number"
              value={state.neural.seed}
              onChange={(e) => updateNeural({ seed: Number(e.target.value) || 0 })}
            />
          </div>
        </div>
      )}

      {/* Always-visible Preprocessing Pipeline */}
      <div className="section-divider">
        <span>
          Preprocessing Pipeline{' '}
          <span className="mono" style={{ color: `var(--model-${accent})`, marginLeft: 4 }}>
            {currentPreproc.missing}_{currentPreproc.encoding}_{currentPreproc.scaling}
          </span>
        </span>
        {onCopyPreproc && copyFromLabel && (
          <button
            type="button"
            className="btn btn-sm"
            onClick={onCopyPreproc}
            title={`Copy ${copyFromLabel} preprocessing here`}
          >
            <Link2 size={12} /> Copy from {copyFromLabel}
          </button>
        )}
      </div>

      <div className="form-grid-3">
        <div className="field">
          <label>Missing Values</label>
          <select
            value={currentPreproc.missing}
            onChange={(e) => updatePreproc({ ...currentPreproc, missing: e.target.value as MissingMethod })}
          >
            {MISSING_OPTS.map((o) => (
              <option key={o.id} value={o.id}>
                {o.label}
              </option>
            ))}
          </select>
          <span className="field-hint">{mHint}</span>
        </div>

        <div className="field">
          <label>Encoding</label>
          <select
            value={currentPreproc.encoding}
            onChange={(e) => updatePreproc({ ...currentPreproc, encoding: e.target.value as EncodingMethod })}
          >
            {ENCODING_OPTS.map((o) => (
              <option key={o.id} value={o.id}>
                {o.label}
              </option>
            ))}
          </select>
          <span className="field-hint">{eHint}</span>
        </div>

        <div className="field">
          <label>Scaling</label>
          <select
            value={currentPreproc.scaling}
            onChange={(e) => updatePreproc({ ...currentPreproc, scaling: e.target.value as ScalingMethod })}
          >
            {SCALING_OPTS.map((o) => (
              <option key={o.id} value={o.id}>
                {o.label}
              </option>
            ))}
          </select>
          <span className="field-hint">{sHint}</span>
        </div>
      </div>
    </div>
  );
};
