import React from 'react';
import { Metrics } from '../ml/types';

interface Props {
  title: string;
  accent: 'a' | 'b';
  metrics: Metrics;
}

export const ConfusionMatrix: React.FC<Props> = ({ title, accent, metrics }) => {
  const { tn, fp, fn, tp, n_samples } = metrics;
  const maxVal = Math.max(tn, fp, fn, tp, 1);

  const cellStyle = (val: number, isDiag: boolean): React.CSSProperties => {
    const ratio = val / maxVal;
    const baseRgb = accent === 'a' ? '56, 189, 248' : '167, 139, 250';
    const alpha = isDiag ? 0.14 + ratio * 0.42 : 0.06 + ratio * 0.25;
    return {
      background: isDiag
        ? `rgba(${baseRgb}, ${alpha.toFixed(2)})`
        : `rgba(248, 113, 113, ${alpha.toFixed(2)})`,
      borderColor: isDiag
        ? `rgba(${baseRgb}, 0.35)`
        : 'rgba(248, 113, 113, 0.28)',
    };
  };

  return (
    <div className="cm-wrap">
      <div style={{ fontSize: 12.5, fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
        <span className={`dot ${accent}`} />
        {title}
        <span className="pill" style={{ marginLeft: 4 }}>n={n_samples}</span>
      </div>
      <div className="cm-grid">
        <div />
        <div className="cm-axis">Pred 0</div>
        <div className="cm-axis">Pred 1</div>

        <div className="cm-axis">True 0</div>
        <div className="cm-cell" style={cellStyle(tn, true)}>
          <div className="cm-num">{tn}</div>
          <div className="cm-tag">TN</div>
        </div>
        <div className="cm-cell" style={cellStyle(fp, false)}>
          <div className="cm-num">{fp}</div>
          <div className="cm-tag">FP</div>
        </div>

        <div className="cm-axis">True 1</div>
        <div className="cm-cell" style={cellStyle(fn, false)}>
          <div className="cm-num">{fn}</div>
          <div className="cm-tag">FN</div>
        </div>
        <div className="cm-cell" style={cellStyle(tp, true)}>
          <div className="cm-num">{tp}</div>
          <div className="cm-tag">TP</div>
        </div>
      </div>
    </div>
  );
};
