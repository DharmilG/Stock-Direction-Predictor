export const gradedLogClasses = {
  toolbar: 'toolbar',
  input: 'input',
} as const;

export const REASON_LABELS: Record<string, string> = {
  POST_SIGNAL_FILING_SHOCK: 'Post-Signal News',
  SECTOR_MACRO_WAVE: 'Sector Wave',
  IGNORED_CONTEXT_WARNING: 'Context Warning',
  SLOW_BLEED_OR_REBOUND_FAIL: 'Driver Failure',
  MARKET_NOISE: 'Noise',
};

export function reasonDot(reason: string | null | undefined): string {
  switch (reason) {
    case 'POST_SIGNAL_FILING_SHOCK':
      return 'dot-amber';
    case 'SECTOR_MACRO_WAVE':
      return 'dot-amber';
    case 'IGNORED_CONTEXT_WARNING':
      return 'dot-red';
    case 'SLOW_BLEED_OR_REBOUND_FAIL':
      return 'dot-red';
    default:
      return '';
  }
}
