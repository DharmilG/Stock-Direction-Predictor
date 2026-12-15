import { KpiCard } from '../../../shared/components/KpiCard/KpiCard';
import { formatInt } from '../../../shared/utils/format';
import type { OutlookKpiRowProps } from './outlookKpiRow.types';
import { outlookKpiClasses } from './outlookKpiRow.styles';

export function OutlookKpiRow({ rise, fall, aligned, alerts, alertsLabel }: OutlookKpiRowProps) {
  return (
    <div className={outlookKpiClasses.row}>
      <KpiCard label="Expected to Rise (5D)" value={formatInt(rise)} tone="rise" hint="Top decile of the 5-day score" />
      <KpiCard label="Expected to Fall (5D)" value={formatInt(fall)} tone="fall" hint="Bottom decile of the 5-day score" />
      <KpiCard label="High-Conviction Aligned (5D + 20D)" value={formatInt(aligned)} hint="Both horizons in the same tail" />
      <KpiCard
        label="Active Alerts / Drift"
        value={formatInt(alerts)}
        tone={alerts > 0 ? 'caution' : 'default'}
        hint={alertsLabel ?? (alerts > 0 ? 'Features over the drift gate' : 'No features over the drift gate')}
      />
    </div>
  );
}
