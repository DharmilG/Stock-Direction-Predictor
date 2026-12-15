export const targetBookClasses = {
  weightCell: '',
  barTrack: 'bar-track',
  barFill: 'bar-fill',
} as const;

export function weightBarWidth(weight: number): string {
  return `${Math.min(100, Math.max(0, weight * 1000))}%`;
}
