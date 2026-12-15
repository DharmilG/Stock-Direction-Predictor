import { Card } from '../../../shared/components/Card/Card';
import { EmptyState } from '../../../shared/components/EmptyState/EmptyState';
import { formatPct } from '../../../shared/utils/format';
import type { SectorAllocationChartProps } from './sectorAllocationChart.types';
import { sectorChartClasses, sectorWidthPct } from './sectorAllocationChart.styles';

export function SectorAllocationChart({ sectorTotals, cap = 0.25 }: SectorAllocationChartProps) {
  const entries = Object.entries(sectorTotals).sort((a, b) => b[1] - a[1]);
  return (
    <Card title="Sector Allocation" eyebrow={`Against the ${formatPct(cap)} single-sector cap`}>
      {entries.length ? (
        <div role="img" aria-label="Sector weights against the 25 percent cap">
          {entries.map(([sector, weight]) => (
            <div key={sector} className={sectorChartClasses.row}>
              <span>{sector}</span>
              <span className={sectorChartClasses.track}>
                <span className={sectorChartClasses.fill} style={{ width: sectorWidthPct(weight) }} />
                <span
                  className={sectorChartClasses.capLine}
                  style={{ left: `${cap * 100}%` }}
                  title={`Cap ${formatPct(cap)}`}
                />
              </span>
              <span className="num" style={{ textAlign: 'right' }}>{formatPct(weight)}</span>
            </div>
          ))}
          <div className="muted" style={{ fontSize: 12, marginTop: 8 }}>
            Red line marks the {formatPct(cap)} sector cap.
          </div>
        </div>
      ) : (
        <EmptyState title="No sector weights yet" detail="Sector totals appear with the next daily run." />
      )}
    </Card>
  );
}
