import { Card } from '../../../shared/components/Card/Card';
import { EmptyState } from '../../../shared/components/EmptyState/EmptyState';
import { formatDate } from '../../../shared/utils/format';
import type { RollingIcChartProps } from './rollingIcChart.types';

const W = 720;
const H = 220;
const PAD = 36;

export function RollingIcChart({ points, note }: RollingIcChartProps) {
  if (!points.length) {
    return (
      <Card title="5-Day Prediction Accuracy Over Time" eyebrow="Realized Rank IC per graded decision date" flush>
        <EmptyState
          title="Pending — no 5-day cohort graded yet"
          detail={note ?? 'The first 5-day grades land six sessions after the first post-M8 decision date.'}
        />
      </Card>
    );
  }
  const maxAbs = Math.max(0.05, ...points.map((p) => Math.abs(p.rank_ic ?? 0)));
  const slot = (W - PAD * 2) / points.length;
  const barW = Math.max(6, slot * 0.62);
  const y0 = H / 2;
  const scale = (H / 2 - PAD) / maxAbs;
  return (
    <Card title="5-Day Prediction Accuracy Over Time" eyebrow="Realized Rank IC per graded decision date" flush>
      <div style={{ padding: '12px 16px 0' }}>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Realized 5-day Rank IC by graded decision date" style={{ display: 'block' }}>
          <line x1={PAD} x2={W - PAD} y1={y0} y2={y0} stroke="#171717" strokeWidth="1" />
          {points.map((p, i) => {
            const ic = p.rank_ic;
            if (ic == null || !Number.isFinite(ic)) return null;
            const h = Math.abs(ic) * scale;
            const x = PAD + i * slot + (slot - barW) / 2;
            return (
              <g key={`${p.date}-${i}`}>
                <rect
                  x={x}
                  y={ic >= 0 ? y0 - h : y0}
                  width={barW}
                  height={Math.max(1, h)}
                  fill={ic >= 0 ? '#0a7f5a' : '#dc2626'}
                >
                  <title>{`${formatDate(p.date)}: IC ${ic.toFixed(4)}`}</title>
                </rect>
              </g>
            );
          })}
          <text x={PAD} y={H - 10} fontSize="11" fill="#666666">{formatDate(points[0]?.date ?? null)}</text>
          <text x={W - PAD} y={H - 10} fontSize="11" fill="#666666" textAnchor="end">
            {formatDate(points[points.length - 1]?.date ?? null)}
          </text>
        </svg>
      </div>
      {note && (
        <div className="muted" style={{ padding: '0 16px 12px', fontSize: 12 }}>{note}</div>
      )}
    </Card>
  );
}
