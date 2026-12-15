import type { KpiCardProps } from './kpiCard.types';
import { kpiClasses, kpiToneClass } from './kpiCard.styles';

export function KpiCard({ label, value, hint, tone = 'default' }: KpiCardProps) {
  return (
    <div className={kpiClasses.root}>
      <div className={kpiClasses.label}>{label}</div>
      <div className={kpiToneClass(tone)}>{value}</div>
      {hint && <div className={kpiClasses.hint}>{hint}</div>}
    </div>
  );
}
