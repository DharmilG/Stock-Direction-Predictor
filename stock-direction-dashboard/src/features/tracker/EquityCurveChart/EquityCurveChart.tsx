import { Card } from '../../../shared/components/Card/Card';
import { EmptyState } from '../../../shared/components/EmptyState/EmptyState';
import { formatDate } from '../../../shared/utils/format';
import type { EquityCurveChartProps } from './equityCurveChart.types';
import { equityChartClasses } from './equityCurveChart.styles';

const W = 720;
const H = 240;
const PAD = 36;

export function EquityCurveChart({ series, nextResolutionDate }: EquityCurveChartProps) {
  const rows = series.filter((p) => p.paper_cum_pct != null);
  if (!rows.length) {
    return (
      <Card title="Cumulative Paper Return vs Benchmarks" eyebrow="20-day cohorts" flush>
        <EmptyState
          title="Pending — first 20-day cohort has not resolved"
          detail={`Paper returns grade 21 sessions after each decision. Next resolution: ${formatDate(nextResolutionDate)}.`}
        />
      </Card>
    );
  }

  const values = rows.flatMap((p) =>
    [p.paper_cum_pct, p.ew200_cum_pct, p.nifty50_cum_pct].filter(
      (v): v is number => v != null,
    ),
  );
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const span = max - min || 1;
  const x = (i: number) => PAD + (i * (W - PAD * 2)) / Math.max(1, rows.length - 1 || 1);
  const y = (v: number) => H - PAD - ((v - min) / span) * (H - PAD * 2);
  const line = (pick: (p: (typeof rows)[number]) => number | null) =>
    rows
      .map((p, i) => {
        const v = pick(p);
        return v == null ? null : `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      })
      .filter(Boolean)
      .join(' ');

  return (
    <Card title="Cumulative Paper Return vs Benchmarks" eyebrow="20-day cohorts · compounded" flush>
      <div style={{ padding: '12px 16px 0' }}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          width="100%"
          role="img"
          aria-label="Cumulative paper return versus equal-weight NIFTY 200 and NIFTY 50"
          style={{ display: 'block' }}
        >
          <line x1={PAD} x2={W - PAD} y1={y(0)} y2={y(0)} stroke="#eaeaea" strokeWidth="1" />
          <path d={line((p) => p.paper_cum_pct)} fill="none" stroke="#171717" strokeWidth="2" />
          <path d={line((p) => p.ew200_cum_pct)} fill="none" stroke="#999999" strokeWidth="1.5" />
          <path d={line((p) => p.nifty50_cum_pct)} fill="none" stroke="#666666" strokeWidth="1.5" strokeDasharray="5 4" />
          <text x={PAD} y={H - 10} fontSize="11" fill="#666666">
            {formatDate(rows[0]?.date ?? null)}
          </text>
          <text x={W - PAD} y={H - 10} fontSize="11" fill="#666666" textAnchor="end">
            {formatDate(rows[rows.length - 1]?.date ?? null)}
          </text>
        </svg>
      </div>
      <div className={equityChartClasses.legend}>
        <span className={equityChartClasses.legendItem}>
          <span className={equityChartClasses.swatch} /> Live Shadow Paper Portfolio
        </span>
        <span className={equityChartClasses.legendItem}>
          <span className={equityChartClasses.swatchGray} /> Equal-Weight NIFTY 200
        </span>
        <span className={equityChartClasses.legendItem}>
          <span className={equityChartClasses.swatchDashed} /> NIFTY 50
        </span>
      </div>
    </Card>
  );
}
