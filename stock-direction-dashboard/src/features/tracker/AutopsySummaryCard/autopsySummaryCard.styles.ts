export const autopsyClasses = {
  reasonRow: 'sector-row',
  reasonTrack: 'sector-track',
  reasonFill: 'sector-fill',
} as const;

export const REASON_LABELS: Record<string, string> = {
  POST_SIGNAL_FILING_SHOCK: 'Post-Signal News',
  SECTOR_MACRO_WAVE: 'Sector Wave',
  IGNORED_CONTEXT_WARNING: 'Context Warning',
  SLOW_BLEED_OR_REBOUND_FAIL: 'Driver Failure',
  MARKET_NOISE: 'Noise',
};

export const REASON_ORDER = [
  'POST_SIGNAL_FILING_SHOCK',
  'SECTOR_MACRO_WAVE',
  'IGNORED_CONTEXT_WARNING',
  'SLOW_BLEED_OR_REBOUND_FAIL',
  'MARKET_NOISE',
];
