export const ROUTES = {
  predictions: '/',
  portfolio: '/portfolio',
  tracker: '/tracker',
} as const;

export type RoutePath = (typeof ROUTES)[keyof typeof ROUTES];

export const NAV_ITEMS: Array<{ path: RoutePath; label: string }> = [
  { path: ROUTES.predictions, label: 'Predictions' },
  { path: ROUTES.portfolio, label: 'Portfolio & Screener' },
  { path: ROUTES.tracker, label: 'Accuracy Tracker' },
];

export const FLOW_TAG_LABELS: Record<string, string> = {
  JUSTIFIED_UP: 'Justified Up',
  JUSTIFIED_DOWN: 'Justified Down',
  UNJUSTIFIED_SPIKE: 'Unjustified Spike',
  UNJUSTIFIED_DIP: 'Unjustified Dip',
  NEUTRAL: 'Neutral Flow',
};

export const ALIGNMENT_LABELS: Record<string, string> = {
  ALIGNED_UP: '5D + 20D Up',
  ALIGNED_DOWN: '5D + 20D Down',
  '5D_ONLY_UP': '5D Only Up',
  '5D_ONLY_DOWN': '5D Only Down',
  MIXED: 'Mixed',
};

export const SIGNAL_LABELS: Record<string, string> = {
  RISE: 'Rise',
  FALL: 'Fall',
  NEUTRAL: 'Neutral',
  UP: 'Rise',
  DOWN: 'Fall',
  FLAT: 'Neutral',
};
