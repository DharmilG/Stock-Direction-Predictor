import { KpiCard } from '../../../shared/components/KpiCard/KpiCard';
import { formatPct, formatPctValue, formatScore } from '../../../shared/utils/format';
import type { TrackerKpiRowProps } from './trackerKpiRow.types';
import { trackerKpiClasses } from './trackerKpiRow.styles';

export function TrackerKpiRow({ cum5dIc, hitRate, paperCagr, benchCagr, resolvedCount, pendingCount }: TrackerKpiRowProps) {
  const paperLabel =
    paperCagr != null && benchCagr != null
      ? `${formatPctValue((paperCagr - benchCagr) * 100)} vs EW200`
      : 'Pending';
  return (
    <div className={trackerKpiClasses.row}>
      <KpiCard
        label="Cumulative 5D Realized Rank IC"
        value={cum5dIc != null ? formatScore(cum5dIc) : 'Pending'}
        tone={cum5dIc != null && cum5dIc > 0 ? 'rise' : cum5dIc != null && cum5dIc < 0 ? 'fall' : 'default'}
        hint={cum5dIc != null ? 'Mean daily Rank IC on graded dates' : 'Grades six sessions after each decision'}
      />
      <KpiCard
        label="5D Directional Hit Rate"
        value={hitRate != null ? formatPct(hitRate, 1) : 'Pending'}
        hint={hitRate != null ? 'Rise/Fall calls matched' : 'Grades six sessions after each decision'}
      />
      <KpiCard
        label="20D Paper Return vs EW NIFTY 200"
        value={paperLabel}
        tone={paperCagr != null && benchCagr != null ? (paperCagr >= benchCagr ? 'rise' : 'fall') : 'default'}
        hint={paperCagr != null ? `Paper ${formatPct(paperCagr)} · EW200 ${formatPct(benchCagr)}` : 'First 20-day cohort pending'}
      />
      <KpiCard
        label="Resolved vs Pending Predictions"
        value={`${resolvedCount} / ${pendingCount}`}
        hint="Rows whose horizon has / has not traded"
      />
    </div>
  );
}
