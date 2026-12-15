export const sectorChartClasses = {
  row: 'sector-row',
  track: 'sector-track',
  fill: 'sector-fill',
  capLine: 'sector-cap-line',
} as const;

export function sectorWidthPct(weight: number): string {
  return `${Math.min(100, Math.max(0, weight * 100))}%`;
}
