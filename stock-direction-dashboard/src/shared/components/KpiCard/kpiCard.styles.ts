import { cn } from '../../utils/cn';
import type { KpiCardProps } from './kpiCard.types';

export const kpiClasses = {
  root: 'kpi-card',
  label: 'kpi-label',
  value: 'kpi-value',
  hint: 'kpi-hint',
} as const;

export function kpiValueClass(tone: KpiCardProps['tone']): string {
  if (tone === 'rise') return 'pos';
  if (tone === 'fall') return 'neg';
  return '';
}

export function kpiToneClass(tone: KpiCardProps['tone']): string {
  return cn(kpiClasses.value, kpiValueClass(tone));
}
