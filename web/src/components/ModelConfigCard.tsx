import React from 'react';
import { Database, Cpu, Copy, Upload, Download } from 'lucide-react';
import type {
  EncodingMethod,
  KnnConfig,
  KnnMetric,
  KSelectionMethod,
  MissingMethod,
  MlpActivation,
  ModelSlotState,
  NeuralConfig,
  NeuralVariant,
  PreprocConfig,
  RunResult,
  SavedModelEntry,
  ScalingMethod,
  SingleUnitActivation,
} from '../ml/types';
import {
  MISSING_OPTIONS,
  ENCODING_OPTIONS,
  SCALING_OPTIONS,
  FF_ACTIVATIONS,
  MLP_ACTIVATIONS,
  BUILTIN_PRESETS,
  downloadJson,
} from '../ml/engine';

export function applyPreset(
  state: ModelSlotState,
  presetKey: string,
  importedModels: Record<string, SavedModelEntry> = {}
): ModelSlotState {
  const builtin = BUILTIN_PRESETS[presetKey];
  if (builtin) {
    return {
      family: builtin.family,
      savedPreset: presetKey,
      knn: builtin.knn ? { ...state.knn, ...builtin.knn, preproc: { ...state.knn.preproc, ...builtin.knn.preproc } } : state.knn,
      neural: builtin.neural ? { ...state.neural, ...builtin.neural, preproc: { ...state.neural.preproc, ...builtin.neural.preproc } } : state.neural,
    };
  }
  const imp = importedModels[presetKey];
  if (imp) {
    const isKnn = Array.isArray(imp.weights?.X_train);
    const isMlp = Array.isArray(imp.weights?.W1);
    const p = imp.preprocessing;
    const preproc: PreprocConfig = {
      missing: (p?.missing_value?.method || 'M1') as MissingMethod,
      encoding: (p?.encoding?.method || 'E3') as EncodingMethod,
      scaling: (p?.scaling?.method || 'S3') as ScalingMethod,
    };
    return {
      family: isKnn ? 'knn' : 'neural',
      savedPreset: presetKey,
      knn: isKnn
        ? {
            ...state.knn,
            k: Number(imp.weights.k?.[0] ?? imp.config?.k ?? 11),
            metric: String(imp.weights.metric?.[0] ?? imp.config?.distance ?? 'manhattan') as KnnMetric,
            preproc,
          }
        : state.knn,
      neural: !isKnn
        ? {
            ...state.neural,
            variant: (isMlp ? 'mlp3' : 'single') as NeuralVariant,
            hiddenNeurons: isMlp ? (imp.weights.b1?.length || 3) : state.neural.hiddenNeurons,
            mlpActivation: (isMlp ? (imp.config?.hidden_activation || 'relu') : state.neural.mlpActivation) as MlpActivation,
            singleActivation: (!isMlp ? (imp.config?.activation || imp.weights?.activation?.[0] || 'Sigmoid') : state.neural.singleActivation) as SingleUnitActivation,
            lr: Number(imp.config?.lr ?? imp.weights?.lr?.[0] ?? 0.5),
            epochs: Number(imp.config?.epochs ?? imp.weights?.epochs?.[0] ?? 100),
            threshold: Number(imp.config?.threshold ?? imp.weights?.threshold?.[0] ?? 0.5),
            preproc,
          }
        : state.neural,
    };
  }
  return state;
}

interface Props {
  slotLabel: string;
  slotKey: 'a' | 'b';
  accent: 'a' | 'b';
  state: ModelSlotState;
  onChange: (next: ModelSlotState) => void;
  onCopyPreproc?: () => void;
  copyFromLabel?: string;
  onOpenImport: (slot: 'a' | 'b') => void;
  importedModels: Record<string, SavedModelEntry>;
  evaluated: RunResult | null;
  isDirty: boolean;
}

export const ModelConfigCard: React.FC<Props> = ({
  slotLabel, slotKey, accent, state, onChange, onCopyPreproc, copyFromLabel, onOpenImport, importedModels, evaluated, isDirty,
}) => {
  const preproc = state.family === 'knn' ? state.knn.preproc : state.neural.preproc;
  const setPreproc = (next: PreprocConfig) => {
    if (state.family === 'knn') onChange({ ...state, savedPreset: null, knn: { ...state.knn, preproc: next } });
    else onChange({ ...state, savedPreset: null, neural: { ...state.neural, preproc: next } });
  };
  const setKnn = (patch: Partial<KnnConfig>) => onChange({ ...state, savedPreset: null, knn: { ...state.knn, ...patch } });
  const setNn = (patch: Partial<NeuralConfig>) => onChange({ ...state, savedPreset: null, neural: { ...state.neural, ...patch } });

  const isImportedActive = !!(state.savedPreset && importedModels[state.savedPreset]);
  const isSavedActive = !!(state.savedPreset && BUILTIN_PRESETS[state.savedPreset]);
  const importedEntries = Object.entries(importedModels || {});

  const mHint = MISSING_OPTIONS.find((o) => o.id === preproc.missing)?.hint;
  const eHint = ENCODING_OPTIONS.find((o) => o.id === preproc.encoding)?.hint;
  const sHint = SCALING_OPTIONS.find((o) => o.id === preproc.scaling)?.hint;

  return (
    <div className={`card accent-${accent}`}>
      <div className="card-head">
        <div>
          <h2 className="card-title">
            <span className={`dot ${accent}`} />
            {slotLabel} — {state.family === 'knn' ? 'K-Nearest Neighbors' : 'Neural Network'}
          </h2>
          <p className="card-sub">{evaluated?.subtitle || 'Configure model & preprocessing pipeline'}</p>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, justifyContent: 'flex-end' }}>
          {isImportedActive ? (
            <span className="pill good"><Upload size={11} /> Imported</span>
          ) : isSavedActive ? (
            <span className="pill good"><Database size={11} /> Saved checkpoint</span>
          ) : (
            <span className={`pill ${isDirty ? 'warn' : accent}`}><Cpu size={11} /> {isDirty ? 'Updating…' : 'Live trained'}</span>
          )}
          {evaluated?.trainTimeMs !== undefined && (
            <span className={`pill ${accent} mono`}>{evaluated.trainTimeMs.toFixed(0)} ms</span>
          )}
        </div>
      </div>

      <div className="form-grid" style={{ marginBottom: 6 }}>
        <div className="field">
          <label>Model Family</label>
          <select value={state.family} onChange={(e) => onChange({ ...state, family: e.target.value as 'knn' | 'neural', savedPreset: null })}>
            <option value="knn">KNN (K-Nearest Neighbors)</option>
            <option value="neural">Neural Network (MLP / Feedforward)</option>
          </select>
        </div>
        <div className="field">
          <label>
            <span>Pre-Trained Checkpoint</span>
            <span style={{ display: 'flex', gap: 5 }}>
              <button type="button" className="btn btn-xs" onClick={() => onOpenImport(slotKey)} title="Import JSON model">
                <Upload size={10} /> Import
              </button>
              {evaluated?.exportPayload && (
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => downloadJson(`${evaluated.exportPayload.key}.json`, evaluated.exportPayload)}
                  title="Export this model as JSON"
                >
                  <Download size={10} />
                </button>
              )}
            </span>
          </label>
          <select
            value={state.savedPreset || ''}
            onChange={(e) => {
              const v = e.target.value;
              onChange(v ? applyPreset(state, v, importedModels) : { ...state, savedPreset: null });
            }}
          >
            <option value="">Custom live configuration</option>
            {importedEntries.length > 0 && (
              <optgroup label="Imported Pre-Trained Models">
                {importedEntries.map(([k]) => (
                  <option key={k} value={k}>[Imported] {k}</option>
                ))}
              </optgroup>
            )}
            <optgroup label="Built-in KNN Checkpoints">
              <option value="best_knn_cv">best_knn_cv — K=11, Manhattan (M3_E3_S2)</option>
              <option value="best_knn_val">best_knn_val — K=3, Manhattan (M3_E3_S2)</option>
            </optgroup>
            <optgroup label="Built-in Neural Checkpoints">
              <option value="best_mlp_3hidden">best_mlp_3hidden — ReLU, LR=0.5, EP=300</option>
              <option value="best_feedforward">best_feedforward — 0-Hid Leaky ReLU, LR=0.1</option>
              <option value="baseline_sigmoid_ff">baseline_sigmoid_ff — 0-Hid Sigmoid (thr=0.4)</option>
            </optgroup>
          </select>
        </div>
      </div>

      <div className="section-divider">
        <span>{state.family === 'knn' ? 'KNN Final Settings' : 'Neural Network Final Settings'}</span>
        {(isSavedActive || isImportedActive) && (
          <span style={{ fontSize: 10.5, color: 'var(--text-muted)', textTransform: 'none', letterSpacing: 0 }}>
            Tweak any knob to retrain live
          </span>
        )}
      </div>

      {state.family === 'knn' ? (
        <div className="form-grid">
          <div className="field">
            <label>K Selection Method</label>
            <select value={state.knn.kMethod || 'manual'} onChange={(e) => setKnn({ kMethod: e.target.value as KSelectionMethod })}>
              <option value="manual">Manual K (slider)</option>
              <option value="val">Auto — Validation Set (K=1..19)</option>
              <option value="cv5">Auto — Stratified 5-Fold CV (K=1..19)</option>
            </select>
          </div>
          <div className="field">
            <label>Distance Metric</label>
            <select value={state.knn.metric} onChange={(e) => setKnn({ metric: e.target.value as KnnMetric })}>
              <option value="manhattan">Manhattan (L1)</option>
              <option value="euclidean">Euclidean (L2)</option>
            </select>
          </div>
          <div className={`field full ${accent === 'b' ? 'b-range' : ''}`}>
            <label>
              <span>
                {(state.knn.kMethod || 'manual') === 'manual'
                  ? 'Neighbors (K)'
                  : `Neighbors (K) — Auto picked K = ${evaluated?.selectedK ?? state.knn.k}`}
              </span>
              <span className="mono" style={{ color: `var(--model-${accent})` }}>
                K = {(state.knn.kMethod || 'manual') === 'manual' ? state.knn.k : (evaluated?.selectedK ?? state.knn.k)}
              </span>
            </label>
            <input
              type="range"
              min={1} max={25} step={2}
              disabled={(state.knn.kMethod || 'manual') !== 'manual'}
              value={(state.knn.kMethod || 'manual') === 'manual' ? state.knn.k : (evaluated?.selectedK ?? state.knn.k)}
              onChange={(e) => setKnn({ k: Number(e.target.value), kMethod: 'manual' })}
              style={{ opacity: (state.knn.kMethod || 'manual') === 'manual' ? 1 : 0.45 }}
            />
          </div>
        </div>
      ) : (
        <div className="form-grid">
          <div className="field">
            <label>Architecture</label>
            <select value={state.neural.variant} onChange={(e) => setNn({ variant: e.target.value as NeuralVariant })}>
              <option value="mlp3">1-Hidden-Layer MLP (BCE)</option>
              <option value="single">0-Hidden Single-Layer FF</option>
            </select>
          </div>
          {state.neural.variant === 'mlp3' ? (
            <div className="field">
              <label>Hidden Activation</label>
              <select value={state.neural.mlpActivation} onChange={(e) => setNn({ mlpActivation: e.target.value as MlpActivation })}>
                {MLP_ACTIVATIONS.map((a) => <option key={a.value} value={a.value}>{a.label}</option>)}
              </select>
            </div>
          ) : (
            <div className="field">
              <label>Activation</label>
              <select value={state.neural.singleActivation} onChange={(e) => setNn({ singleActivation: e.target.value as SingleUnitActivation })}>
                {FF_ACTIVATIONS.map((a) => <option key={a} value={a}>{a}</option>)}
              </select>
            </div>
          )}
          <div className="field">
            <label>
              <span>Learning Rate</span>
              <span className="mono" style={{ color: `var(--model-${accent})` }}>{state.neural.lr}</span>
            </label>
            <select value={state.neural.lr} onChange={(e) => setNn({ lr: Number(e.target.value) })}>
              {[0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1].map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </div>
          <div className="field">
            <label>
              <span>Epochs</span>
              <span className="mono" style={{ color: `var(--model-${accent})` }}>{state.neural.epochs}</span>
            </label>
            <select value={state.neural.epochs} onChange={(e) => setNn({ epochs: Number(e.target.value) })}>
              {[100, 200, 300, 500, 1000, 2000].map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </div>
          {state.neural.variant === 'mlp3' && (
            <div className={`field ${accent === 'b' ? 'b-range' : ''}`}>
              <label>
                <span>Hidden Neurons</span>
                <span className="mono" style={{ color: `var(--model-${accent})` }}>{state.neural.hiddenNeurons}</span>
              </label>
              <input type="range" min={1} max={8} step={1} value={state.neural.hiddenNeurons} onChange={(e) => setNn({ hiddenNeurons: Number(e.target.value) })} />
            </div>
          )}
          <div className={`field ${accent === 'b' ? 'b-range' : ''}`}>
            <label>
              <span>Decision Threshold</span>
              <span className="mono" style={{ color: `var(--model-${accent})` }}>{state.neural.threshold.toFixed(2)}</span>
            </label>
            <input type="range" min={0.2} max={0.8} step={0.05} value={state.neural.threshold} onChange={(e) => setNn({ threshold: Number(e.target.value) })} />
          </div>
          <div className="field">
            <label>Random Seed</label>
            <input type="number" value={state.neural.seed} onChange={(e) => setNn({ seed: Number(e.target.value) || 0 })} />
          </div>
        </div>
      )}

      <div className="section-divider">
        <span>
          Preprocessing Pipeline{' '}
          <span className="mono" style={{ color: `var(--model-${accent})`, marginLeft: 4 }}>
            {preproc.missing}_{preproc.encoding}_{preproc.scaling}
          </span>
        </span>
        {onCopyPreproc && (
          <button type="button" className="btn btn-sm" onClick={onCopyPreproc}>
            <Copy size={11} /> Copy from {copyFromLabel}
          </button>
        )}
      </div>

      <div className="form-grid-3">
        <div className="field">
          <label>Missing Values</label>
          <select value={preproc.missing} onChange={(e) => setPreproc({ ...preproc, missing: e.target.value as MissingMethod })}>
            {MISSING_OPTIONS.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
          </select>
          <span className="field-hint">{mHint}</span>
        </div>
        <div className="field">
          <label>Encoding</label>
          <select value={preproc.encoding} onChange={(e) => setPreproc({ ...preproc, encoding: e.target.value as EncodingMethod })}>
            {ENCODING_OPTIONS.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
          </select>
          <span className="field-hint">{eHint}</span>
        </div>
        <div className="field">
          <label>Scaling</label>
          <select value={preproc.scaling} onChange={(e) => setPreproc({ ...preproc, scaling: e.target.value as ScalingMethod })}>
            {SCALING_OPTIONS.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
          </select>
          <span className="field-hint">{sHint}</span>
        </div>
      </div>
    </div>
  );
};
