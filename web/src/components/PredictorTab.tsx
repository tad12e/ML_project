import React, { useMemo, useState } from 'react';
import { UserCheck, Shuffle } from 'lucide-react';
import type { DatasetPayload, PassengerInput, RunResult } from '../ml/types';
import { getSplits } from '../ml/engine';

const PRESETS: Array<{ label: string; data: PassengerInput }> = [
  { label: '1st-Class Woman', data: { Pclass: 1, Sex: 'female', Age: 29, SibSp: 0, Parch: 0, Fare: 100, Embarked: 'C' } },
  { label: '3rd-Class Man', data: { Pclass: 3, Sex: 'male', Age: 26, SibSp: 0, Parch: 0, Fare: 7.9, Embarked: 'S' } },
  { label: '2nd-Class Child', data: { Pclass: 2, Sex: 'male', Age: 6, SibSp: 1, Parch: 1, Fare: 26, Embarked: 'S' } },
];

interface Props {
  dataset: DatasetPayload;
  modelA: RunResult;
  modelB: RunResult;
}

export const PredictorTab: React.FC<Props> = ({ dataset, modelA, modelB }) => {
  const [form, setForm] = useState<PassengerInput>(PRESETS[0].data);
  const [actual, setActual] = useState<{ name: string; survived: number } | null>(null);
  const testRows = useMemo(() => getSplits(dataset).testRows, [dataset]);
  const resA = useMemo(() => modelA.predictOne(form), [modelA, form]);
  const resB = useMemo(() => modelB.predictOne(form), [modelB, form]);

  const pickRandom = () => {
    const d = testRows[Math.floor(Math.random() * testRows.length)];
    setForm({
      Pclass: d.Pclass,
      Sex: (d.Sex === 'female' ? 'female' : 'male'),
      Age: d.Age, SibSp: d.SibSp, Parch: d.Parch, Fare: d.Fare,
      Embarked: (d.Embarked === 'C' || d.Embarked === 'Q' || d.Embarked === 'S') ? d.Embarked : 'S',
    });
    setActual({ name: d.Name, survived: d.Survived });
  };

  const renderResult = (accent: 'a' | 'b', label: string, subtitle: string, res: { pred: number; score: number | null; isProb: boolean }) => {
    const survived = res.pred === 1;
    const prob = res.score !== null && res.isProb ? Math.max(0, Math.min(100, res.score * 100)) : null;
    const color = survived ? 'var(--good)' : 'var(--bad)';
    return (
      <div className="pred-result" style={{ borderTop: `2px solid var(--model-${accent})` }}>
        <div>
          <div style={{ fontSize: 12.5, fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
            <span className={`dot ${accent}`} /> {label}
          </div>
          <div style={{ fontSize: 11.5, color: 'var(--text-dim)', marginTop: 2 }}>{subtitle}</div>
        </div>
        <div className="pred-big" style={{ color }}>{survived ? 'Survived (1)' : 'Did Not Survive (0)'}</div>
        {prob !== null ? (
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 6 }}>
              <span style={{ color: 'var(--text-muted)' }}>Survival probability</span>
              <span className="mono" style={{ fontWeight: 600 }}>{prob.toFixed(1)}%</span>
            </div>
            <div className="prob-bar-track">
              <div className="prob-bar-fill" style={{ width: `${prob}%`, background: color }} />
            </div>
          </div>
        ) : (
          <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
            Raw activation score:{' '}
            <span className="mono" style={{ color: 'var(--text)' }}>
              {res.score !== null ? res.score.toFixed(4) : 'discrete (no score)'}
            </span>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="stack-16">
      <div className="card">
        <div className="card-head" style={{ flexWrap: 'wrap' }}>
          <div>
            <h2 className="card-title"><UserCheck size={16} /> Live Passenger Predictor</h2>
            <p className="card-sub">Predicts using the exact Model A &amp; Model B currently loaded (live, saved, or imported checkpoints).</p>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {PRESETS.map((p) => (
              <button key={p.label} type="button" className="btn btn-sm" onClick={() => { setForm(p.data); setActual(null); }}>{p.label}</button>
            ))}
            <button type="button" className="btn btn-sm btn-primary" onClick={pickRandom}><Shuffle size={12} /> Random Test Passenger</button>
          </div>
        </div>

        {actual && (
          <div className="note-box" style={{ marginBottom: 14 }}>
            Loaded from held-out test set: <strong>{actual.name}</strong> — Actual outcome:{' '}
            <span className={`pill ${actual.survived === 1 ? 'good' : 'bad'}`}>
              {actual.survived === 1 ? 'Survived (1)' : 'Did Not Survive (0)'}
            </span>
          </div>
        )}

        <div className="grid-3">
          <div className="field">
            <label>Ticket Class (Pclass)</label>
            <select value={form.Pclass} onChange={(e) => { setForm({ ...form, Pclass: Number(e.target.value) }); setActual(null); }}>
              <option value={1}>1st Class</option>
              <option value={2}>2nd Class</option>
              <option value={3}>3rd Class</option>
            </select>
          </div>
          <div className="field">
            <label>Sex</label>
            <select value={form.Sex} onChange={(e) => { setForm({ ...form, Sex: e.target.value as 'female' | 'male' }); setActual(null); }}>
              <option value="female">female</option>
              <option value="male">male</option>
            </select>
          </div>
          <div className="field">
            <label>Embarked Port</label>
            <select value={form.Embarked || 'S'} onChange={(e) => { setForm({ ...form, Embarked: e.target.value as 'C' | 'Q' | 'S' }); setActual(null); }}>
              <option value="S">S — Southampton</option>
              <option value="C">C — Cherbourg</option>
              <option value="Q">Q — Queenstown</option>
            </select>
          </div>
          <div className="field">
            <label>Age (blank = impute)</label>
            <input type="number" min={0} max={100} value={form.Age ?? ''} onChange={(e) => { setForm({ ...form, Age: e.target.value === '' ? null : Number(e.target.value) }); setActual(null); }} />
          </div>
          <div className="field">
            <label>Fare ($)</label>
            <input type="number" min={0} max={600} step={0.5} value={form.Fare ?? ''} onChange={(e) => { setForm({ ...form, Fare: e.target.value === '' ? null : Number(e.target.value) }); setActual(null); }} />
          </div>
          <div className="form-grid">
            <div className="field">
              <label>Siblings / Spouse</label>
              <input type="number" min={0} max={8} value={form.SibSp} onChange={(e) => { setForm({ ...form, SibSp: Number(e.target.value) || 0 }); setActual(null); }} />
            </div>
            <div className="field">
              <label>Parents / Children</label>
              <input type="number" min={0} max={6} value={form.Parch} onChange={(e) => { setForm({ ...form, Parch: Number(e.target.value) || 0 }); setActual(null); }} />
            </div>
          </div>
        </div>
      </div>

      <div className="grid-2">
        {renderResult('a', modelA.label, modelA.subtitle, resA)}
        {renderResult('b', modelB.label, modelB.subtitle, resB)}
      </div>
    </div>
  );
};
