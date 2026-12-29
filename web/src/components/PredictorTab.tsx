import React, { useMemo, useState } from 'react';
import { Shuffle, User } from 'lucide-react';
import { DatasetPayload, PassengerInput, RunResult } from '../ml/types';
import { getSplits } from '../ml/engine';

const PRESETS: Array<{ label: string; data: PassengerInput; note: string }> = [
  {
    label: '1st-Class Woman',
    note: 'Historically high survival rate',
    data: { Pclass: 1, Sex: 'female', Age: 29, SibSp: 0, Parch: 0, Fare: 100, Embarked: 'C' },
  },
  {
    label: '3rd-Class Man',
    note: 'Historically low survival rate',
    data: { Pclass: 3, Sex: 'male', Age: 26, SibSp: 0, Parch: 0, Fare: 7.9, Embarked: 'S' },
  },
  {
    label: '2nd-Class Child',
    note: 'Child traveling with parents',
    data: { Pclass: 2, Sex: 'male', Age: 6, SibSp: 1, Parch: 1, Fare: 26, Embarked: 'S' },
  },
];

export const PredictorTab: React.FC<{
  dataset: DatasetPayload;
  modelA: RunResult;
  modelB: RunResult;
}> = ({ dataset, modelA, modelB }) => {
  const [passenger, setPassenger] = useState<PassengerInput>(PRESETS[0].data);
  const [actualLabel, setActualLabel] = useState<{ name: string; survived: number } | null>(null);

  const testRows = useMemo(() => getSplits(dataset).testRows, [dataset]);

  const predA = useMemo(() => modelA.predictOne(passenger), [modelA, passenger]);
  const predB = useMemo(() => modelB.predictOne(passenger), [modelB, passenger]);

  const pickRandomTest = () => {
    const r = testRows[Math.floor(Math.random() * testRows.length)];
    setPassenger({
      Pclass: r.Pclass,
      Sex: (r.Sex as 'female' | 'male') || 'male',
      Age: r.Age,
      SibSp: r.SibSp,
      Parch: r.Parch,
      Fare: r.Fare,
      Embarked: (r.Embarked as 'C' | 'Q' | 'S') || 'S',
    });
    setActualLabel({ name: r.Name, survived: r.Survived });
  };

  const renderResultCard = (
    accent: 'a' | 'b',
    title: string,
    subtitle: string,
    res: { pred: number; score: number | null; isProb: boolean }
  ) => {
    const survived = res.pred === 1;
    const pct = res.score !== null && res.isProb ? Math.max(0, Math.min(100, res.score * 100)) : null;
    const barColor = survived ? 'var(--good)' : 'var(--bad)';
    return (
      <div className="pred-result" style={{ borderTop: `2px solid var(--model-${accent})` }}>
        <div>
          <div style={{ fontSize: 12, fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
            <span className={`dot ${accent}`} />
            {title}
          </div>
          <div style={{ fontSize: 11.5, color: 'var(--text-dim)', marginTop: 2 }}>{subtitle}</div>
        </div>

        <div className="pred-big" style={{ color: survived ? 'var(--good)' : 'var(--bad)' }}>
          {survived ? 'Survived (1)' : 'Did Not Survive (0)'}
        </div>

        {pct !== null ? (
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 6 }}>
              <span style={{ color: 'var(--text-muted)' }}>Survival probability</span>
              <span className="mono" style={{ fontWeight: 600 }}>{pct.toFixed(1)}%</span>
            </div>
            <div className="prob-bar-track">
              <div className="prob-bar-fill" style={{ width: `${pct}%`, background: barColor }} />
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
            <h2 className="card-title">
              <User size={16} /> Live Passenger Predictor
            </h2>
            <p className="card-sub">
              Uses the exact two models currently selected in the <strong>Compare & Configure</strong> tab.
            </p>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setPassenger(p.data);
                  setActualLabel(null);
                }}
              >
                {p.label}
              </button>
            ))}
            <button type="button" className="btn btn-sm btn-primary" onClick={pickRandomTest}>
              <Shuffle size={12} /> Random Test Passenger
            </button>
          </div>
        </div>

        {actualLabel && (
          <div className="note-box" style={{ marginBottom: 14 }}>
            Loaded from held-out test set: <strong>{actualLabel.name}</strong> — Actual outcome:{' '}
            <span className={`pill ${actualLabel.survived === 1 ? 'good' : 'bad'}`}>
              {actualLabel.survived === 1 ? 'Survived (1)' : 'Did Not Survive (0)'}
            </span>
          </div>
        )}

        <div className="grid-3">
          <div className="field">
            <label>Ticket Class (Pclass)</label>
            <select
              value={passenger.Pclass}
              onChange={(e) => {
                setPassenger({ ...passenger, Pclass: Number(e.target.value) });
                setActualLabel(null);
              }}
            >
              <option value={1}>1st Class</option>
              <option value={2}>2nd Class</option>
              <option value={3}>3rd Class</option>
            </select>
          </div>
          <div className="field">
            <label>Sex</label>
            <select
              value={passenger.Sex}
              onChange={(e) => {
                setPassenger({ ...passenger, Sex: e.target.value as 'female' | 'male' });
                setActualLabel(null);
              }}
            >
              <option value="female">female</option>
              <option value="male">male</option>
            </select>
          </div>
          <div className="field">
            <label>Embarked Port</label>
            <select
              value={passenger.Embarked || 'S'}
              onChange={(e) => {
                setPassenger({ ...passenger, Embarked: e.target.value as 'C' | 'Q' | 'S' });
                setActualLabel(null);
              }}
            >
              <option value="S">S — Southampton</option>
              <option value="C">C — Cherbourg</option>
              <option value="Q">Q — Queenstown</option>
            </select>
          </div>
          <div className="field">
            <label>Age (blank = impute)</label>
            <input
              type="number"
              min={0}
              max={100}
              step={1}
              value={passenger.Age ?? ''}
              onChange={(e) => {
                setPassenger({
                  ...passenger,
                  Age: e.target.value === '' ? null : Number(e.target.value),
                });
                setActualLabel(null);
              }}
            />
          </div>
          <div className="field">
            <label>Fare ($)</label>
            <input
              type="number"
              min={0}
              max={600}
              step={0.5}
              value={passenger.Fare ?? ''}
              onChange={(e) => {
                setPassenger({
                  ...passenger,
                  Fare: e.target.value === '' ? null : Number(e.target.value),
                });
                setActualLabel(null);
              }}
            />
          </div>
          <div className="form-grid">
            <div className="field">
              <label>Siblings / Spouse</label>
              <input
                type="number"
                min={0}
                max={8}
                value={passenger.SibSp}
                onChange={(e) => {
                  setPassenger({ ...passenger, SibSp: Number(e.target.value) || 0 });
                  setActualLabel(null);
                }}
              />
            </div>
            <div className="field">
              <label>Parents / Children</label>
              <input
                type="number"
                min={0}
                max={6}
                value={passenger.Parch}
                onChange={(e) => {
                  setPassenger({ ...passenger, Parch: Number(e.target.value) || 0 });
                  setActualLabel(null);
                }}
              />
            </div>
          </div>
        </div>
      </div>

      <div className="grid-2">
        {renderResultCard('a', modelA.label, modelA.subtitle, predA)}
        {renderResultCard('b', modelB.label, modelB.subtitle, predB)}
      </div>
    </div>
  );
};
