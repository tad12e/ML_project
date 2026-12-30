import React from 'react';
import { Trophy, Scale, CheckCircle2, AlertCircle, ShieldCheck } from 'lucide-react';
import type { RunResult } from '../ml/types';
import { VERDICT_POLICIES, type VerdictResult } from '../ml/verdict';

function fmtMetric(v: number | null, fmt: 'pct' | 'dec'): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return fmt === 'dec' ? v.toFixed(4) : `${(v * 100).toFixed(1)}%`;
}

interface Props {
  verdict: VerdictResult;
  modelA: RunResult;
  modelB: RunResult;
  split: 'val' | 'test';
  policyId: string;
  onPolicyChange: (id: string) => void;
}

export const VerdictPanel: React.FC<Props> = ({ verdict, modelA, modelB, split, policyId, onPolicyChange }) => {
  const { winner, scoreA, scoreB, winsA, winsB, ties, scorecard, winReasons, tradeOffs, summary } = verdict;
  const winnerClass = winner === 'A' ? 'winner-a' : winner === 'B' ? 'winner-b' : 'winner-tie';
  const badgeStyle: React.CSSProperties = winner === 'A'
    ? { background: 'var(--model-a-bg)', color: 'var(--model-a)', border: '1px solid rgba(59,158,255,0.45)' }
    : winner === 'B'
      ? { background: 'var(--model-b-bg)', color: 'var(--model-b)', border: '1px solid rgba(167,139,250,0.45)' }
      : { background: 'var(--good-bg)', color: 'var(--good)', border: '1px solid rgba(52,211,153,0.45)' };

  return (
    <div className={`card verdict-card ${winnerClass}`}>
      <div className="verdict-hero">
        <div>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
            <span className="verdict-badge" style={badgeStyle}>
              {winner === 'tie' ? <Scale size={13} /> : <Trophy size={13} />}
              {winner === 'tie' ? 'Virtual Tie' : `Best Model: Model ${winner}`}
            </span>
            <span className="pill">{split === 'test' ? 'Held-Out Test Set (n=105)' : 'Validation Set (n=105)'}</span>
          </div>

          <h2 className="verdict-title" style={{ color: winner === 'A' ? 'var(--model-a)' : winner === 'B' ? 'var(--model-b)' : 'var(--good)' }}>
            {winner === 'tie' ? 'Both models perform equally' : winner === 'A' ? modelA.label : modelB.label}
          </h2>
          <p style={{ margin: '4px 0 12px', color: 'var(--text-muted)', fontSize: 13 }}>{summary}</p>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, fontSize: 12 }}>
            {winReasons.length > 0 && (
              <div>
                <div style={{ fontSize: 11, color: 'var(--good)', fontWeight: 600, marginBottom: 4, display: 'flex', alignItems: 'center', gap: 4 }}>
                  <CheckCircle2 size={12} /> Key Advantages
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                  {winReasons.map((r) => <span key={r} className="pill good">{r}</span>)}
                </div>
              </div>
            )}
            {tradeOffs.length > 0 && (
              <div>
                <div style={{ fontSize: 11, color: 'var(--warn)', fontWeight: 600, marginBottom: 4, display: 'flex', alignItems: 'center', gap: 4 }}>
                  <AlertCircle size={12} /> Trade-Offs (Runner-Up Leads)
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                  {tradeOffs.map((r) => <span key={r} className="pill warn">{r}</span>)}
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="verdict-score-box">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
            <span style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: 5 }}>
              <ShieldCheck size={13} /> Selection Objective
            </span>
            <select
              value={policyId}
              onChange={(e) => onPolicyChange(e.target.value)}
              style={{
                background: 'var(--surface-2)', border: '1px solid var(--border-strong)',
                borderRadius: 6, padding: '4px 8px', fontSize: 11.5, outline: 'none',
              }}
            >
              {VERDICT_POLICIES.map((p) => (
                <option key={p.id} value={p.id}>{p.label}</option>
              ))}
            </select>
          </div>
          <div style={{ fontSize: 10.5, color: 'var(--text-dim)', marginTop: -4 }}>
            {VERDICT_POLICIES.find((p) => p.id === policyId)?.desc}
          </div>

          <div className="score-bar-row">
            <div className="score-bar-head">
              <span style={{ color: 'var(--model-a)', fontWeight: 600 }}>Model A {winner === 'A' ? '★' : ''}</span>
              <span className="mono" style={{ fontWeight: 700 }}>{(scoreA * 100).toFixed(1)} / 100</span>
            </div>
            <div className="score-bar-track">
              <div className="score-bar-fill" style={{ width: `${Math.max(0, Math.min(100, scoreA * 100))}%`, background: 'var(--model-a)' }} />
            </div>
          </div>

          <div className="score-bar-row">
            <div className="score-bar-head">
              <span style={{ color: 'var(--model-b)', fontWeight: 600 }}>Model B {winner === 'B' ? '★' : ''}</span>
              <span className="mono" style={{ fontWeight: 700 }}>{(scoreB * 100).toFixed(1)} / 100</span>
            </div>
            <div className="score-bar-track">
              <div className="score-bar-fill" style={{ width: `${Math.max(0, Math.min(100, scoreB * 100))}%`, background: 'var(--model-b)' }} />
            </div>
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, paddingTop: 4, borderTop: '1px solid var(--border)' }}>
            <span className="mono" style={{ color: 'var(--model-a)' }}>A wins {winsA}</span>
            <span className="mono" style={{ color: 'var(--text-dim)' }}>{ties} ties</span>
            <span className="mono" style={{ color: 'var(--model-b)' }}>B wins {winsB}</span>
          </div>
        </div>
      </div>

      <div className="section-divider" style={{ marginTop: 16 }}>
        <span>Head-to-Head Scorecard ({split === 'test' ? 'Test' : 'Validation'} + Generalization)</span>
        <span style={{ fontSize: 10.5, textTransform: 'none', letterSpacing: 0, color: 'var(--text-muted)' }}>
          Lower Val→Test drop = better generalization
        </span>
      </div>

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Criterion</th>
              <th>Model A ({modelA.preprocId})</th>
              <th>Model B ({modelB.preprocId})</th>
              <th>Margin</th>
              <th>Winner</th>
            </tr>
          </thead>
          <tbody>
            {scorecard.map((r) => {
              const diff = (r.a != null && r.b != null) ? Math.abs(r.a - r.b) * 100 : null;
              return (
                <tr key={r.key}>
                  <td><strong>{r.label}</strong></td>
                  <td className="mono" style={{ color: r.rowWinner === 'A' ? 'var(--model-a)' : undefined, fontWeight: r.rowWinner === 'A' ? 700 : 400 }}>
                    {fmtMetric(r.a, r.fmt)}
                  </td>
                  <td className="mono" style={{ color: r.rowWinner === 'B' ? 'var(--model-b)' : undefined, fontWeight: r.rowWinner === 'B' ? 700 : 400 }}>
                    {fmtMetric(r.b, r.fmt)}
                  </td>
                  <td className="mono" style={{ color: 'var(--text-muted)' }}>
                    {diff == null ? '—' : r.fmt === 'dec' ? Math.abs(r.a! - r.b!).toFixed(4) : `${diff.toFixed(1)} pp`}
                  </td>
                  <td>
                    {r.rowWinner === 'A' && <span className="pill a">A ✓</span>}
                    {r.rowWinner === 'B' && <span className="pill b">B ✓</span>}
                    {r.rowWinner === 'tie' && <span className="pill">Tie</span>}
                    {r.rowWinner === '—' && <span className="pill">—</span>}
                  </td>
                </tr>
              );
            })}
            <tr>
              <td><strong>Model Complexity</strong></td>
              <td className="mono" style={{ color: 'var(--text-muted)' }}>{modelA.complexityLabel}</td>
              <td className="mono" style={{ color: 'var(--text-muted)' }}>{modelB.complexityLabel}</td>
              <td className="mono" style={{ color: 'var(--text-dim)' }}>{modelA.trainTimeMs.toFixed(0)}ms vs {modelB.trainTimeMs.toFixed(0)}ms</td>
              <td><span className="pill">Info</span></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
};
