import { Card } from '../../../shared/components/Card/Card';
import { EmptyState } from '../../../shared/components/EmptyState/EmptyState';
import { formatBps } from '../../../shared/utils/format';
import type { ScoreOutcomeChartProps } from './scoreOutcomeChart.types';

const W = 560;
const H = 220;
const PAD = 40;

export function ScoreOutcomeChart({ quintiles }: ScoreOutcomeChartProps) {
  const rows = quintiles.filter((q) => q.mean_excess_bps != null);
  if (!rows.length) {
    return (
      <Card title="Predicted Score vs Actual Return" eyebrow="Mean realized excess by score quintile" flush>
        <EmptyState
          title="Pending — no graded quintiles yet"
          detail="Quintile outcomes appear once resolved 5-day cohorts exist to bucket."
        />
      </Card>
    );
  }
  const maxAbs = Math.max(10, ...rows.map((q) => Math.abs(q.mean_excess_bps ?? 0)));
  const slot = (W - PAD * 2) / rows.length;
  const barW = slot * 0.58;
  const y0 = H / 2;
  const scale = (H / 2 - PAD) / maxAbs;
  return (
    <Card title="Predicted Score vs Actual Return" eyebrow="Mean realized excess by score quintile (Q1 lowest → Q5 highest)" flush>
      <div style={{ padding: '12px 16px 0' }}>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Mean realized excess return by predicted-score quintile" style={{ display: 'block' }}>
          <line x1={PAD} x2={W - PAD} y1={y0} y2={y0} stroke="#171717" strokeWidth="1" />
          {rows.map((q, i) => {
            const v = q.mean_excess_bps ?? 0;
            const h = Math.abs(v) * scale;
            const x = PAD + i * slot + (slot - barW) / 2;
            return (
              <g key={q.quintile}>
                <rect
                  x={x}
                  y={v >= 0 ? y0 - h : y0}
                  width={barW}
                  height={Math.max(1, h)}
                  fill={v >= 0 ? '#067647' : '#b42318'}
                >
                  <title>{`Q${q.quintile}: ${formatBps(v)}`}</title>
                </rect>
                <text x={x + barW / 2} y={H - 24} fontSize="12" fill="#171717" textAnchor="middle">
                  Q{q.quintile}
                </text>
                <text x={x + barW / 2} y={H - 8} fontSize="10" fill="#666666" textAnchor="middle">
                  {formatBps(v)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </Card>
  );
}
