/** Domain contracts for the read-only /dashboard/v2/live/* endpoints. */

export interface Envelope<T> {
  data: T | null;
  as_of: string | null;
  generated_at: string | null;
  mode: string;
  source: { kind: string; artifacts: string[] } | null;
  warnings: string[];
}

export interface CatalystContext {
  status: 'SCORED' | 'KEV_OFFLINE' | 'NO_RECENT_FILING' | string;
  direction: string | null;
  materiality: number | null;
  catalyst_type: string | null;
  headline: string | null;
}

export interface Driver {
  feature: string;
  contribution: number;
  direction: 'bullish' | 'bearish' | string;
}

/** One scored cross-section row (latest endpoint, either variant mapped). */
export interface PredictionRow {
  symbol: string;
  sector: string | null;
  champion_score: number | null;
  score_b?: number | null;
  rank: number | null;
  percentile: number | null;
  signal: string | null;
  target_portfolio_weight: number | null;
  score_5d: number | null;
  rank_5d: number | null;
  signal_5d: string | null;
  alignment: string | null;
  last_close: number | null;
  flow_tag?: string | null;
  catalyst_context?: CatalystContext | null;
  drivers?: Driver[];
  h5_top_drivers?: Driver[];
}

/** One row of the 5-day outlook (summary-5d endpoint). */
export interface SummaryRow {
  symbol: string;
  sector: string | null;
  last_close: number | null;
  score_5d: number | null;
  rank_5d: number | null;
  signal_5d: string | null;
  alignment: string | null;
  rank_20d: number | null;
  signal_20d?: string | null;
  champion_score?: number | null;
  target_portfolio_weight?: number | null;
  top_driver: Driver | null;
  top_drivers?: Driver[];
  h5_top_drivers?: Driver[];
  flow_tag?: string | null;
  catalyst_context?: CatalystContext | null;
}

export interface SummaryCounts {
  eligible?: number;
  RISE?: number;
  FALL?: number;
  NEUTRAL?: number;
  ALIGNED_UP?: number;
  ALIGNED_DOWN?: number;
  [key: string]: number | undefined;
}

export interface ShadowAccuracy {
  status: 'MEASURED' | 'PENDING' | string;
  resolved_rows?: number;
  pending_rows?: number;
  n_dates?: number;
  directional_hit_rate: number | null;
  rank_ic_mean: number | null;
  rolling_20d_rank_ic?: number | null;
  note?: string;
  rise_fall_counts?: Record<string, number>;
}

export interface Summary5dData {
  variant?: string;
  decision_date: string | null;
  next_5_sessions_window: [string, string] | null;
  champion: string | null;
  market_regime: {
    vix_level: number | null;
    regime: string | null;
    drift_status: string | null;
    drift_features_over_gate: number;
    book_annualised_vol_pct: number | null;
    book_vol_method?: string | null;
  };
  summary_counts: SummaryCounts | null;
  top_risers: SummaryRow[];
  top_fallers: SummaryRow[];
  aligned_high_conviction: {
    ALIGNED_UP: SummaryRow[];
    ALIGNED_DOWN: SummaryRow[];
  };
  shadow_5d_accuracy: ShadowAccuracy;
  interpretation: string;
}

export interface PortfolioBook {
  variant?: string;
  decision_date: string | null;
  members: string[];
  weights: Record<string, number>;
  sector_totals: Record<string, number>;
  caps: Record<string, number | null>;
  uncapped_inverse_vol_max_sector_weight: number | null;
  member_detail: PredictionRow[];
  sizing_note: string;
}

export interface LatestData {
  variant?: string;
  decision_date: string | null;
  champion: string | null;
  eligible_symbols: number | null;
  signal_counts: Record<string, number> | null;
  summary_counts?: SummaryCounts | null;
  predictions: PredictionRow[];
}

export interface RealisedBlock {
  n_dates?: number;
  rank_ic_mean: number | null;
  rolling_20d_rank_ic?: number | null;
  rolling_60d_rank_ic?: number | null;
  directional_hit_rate?: number | null;
  rise_fall_counts?: Record<string, number>;
  q5_minus_q1_bps_mean?: number | null;
  [key: string]: unknown;
}

export interface GradedLogRow {
  decision_date: string;
  entry_date?: string | null;
  exit_date?: string | null;
  horizon: number;
  symbol: string;
  sector?: string | null;
  side?: string | null;
  signal: string | null;
  score: number | null;
  actual_return_pct: number | null;
  outcome: 'Hit' | 'Miss' | null;
  verdict?: string | null;
  flow_tag?: string | null;
  top_driver?: string | null;
  reason?: string | null;
  why?: string | null;
  post_signal_shock?: {
    filing_date: string;
    headline: string;
    kev_direction: string | null;
    kev_status?: string;
  } | null;
}

export interface PostMortemSummary {
  total_resolved_active: number;
  correct_count: number;
  wrong_count: number;
  hit_rate_pct: number | null;
  all_days_hit_rate_pct: number | null;
  normal_days_hit_rate_pct: number | null;
  shock_days_rows?: number;
  rank_ic: number | null;
  mean_hit_return_bps: number | null;
  mean_miss_return_bps: number | null;
  miss_reason_counts: Record<string, number>;
  verdict_breakdown?: Record<string, { rows: number; correct: number; hit_rate_pct: number | null }>;
  driver_blame?: Record<string, { hits: number; misses: number }>;
}

export interface PostMortemRecord extends GradedLogRow {
  horizon: number;
  correct: boolean;
}

export interface PostMortemData {
  variant: string;
  generated_at: string;
  summary: PostMortemSummary;
  records: PostMortemRecord[];
  top_hits?: PostMortemRecord[];
  top_misses?: PostMortemRecord[];
  note?: string;
}

export interface QuintileOutcome {
  quintile: number;
  rows: number;
  mean_excess_bps: number | null;
}

export interface EquityPoint {
  date: string;
  paper_cum_pct: number | null;
  ew200_cum_pct: number | null;
  nifty50_cum_pct: number | null;
}

export interface PerDayPoint {
  date: string;
  n: number;
  /** Null for dates whose 5-day leg was never stored (Variant B pre-M8). */
  rank_ic: number | null;
}

export interface ShadowData {
  variant?: string;
  status: string | null;
  ledger_rows: number | null;
  resolved_rows: number | null;
  pending_rows: number | null;
  resolved_rows_h5?: number | null;
  pending_rows_h5?: number | null;
  distinct_decision_dates: number | null;
  realised: RealisedBlock | null;
  realised_h5?: RealisedBlock | null;
  paper_equity: Array<Record<string, number | string>> | null;
  paper_cagr: number | null;
  paper_bench_cagr: number | null;
  per_day: PerDayPoint[] | null;
  per_day_h5?: PerDayPoint[] | null;
  note: string | null;
  next_resolution_date?: string | null;
  first_gradeable_h5_date?: string | null;
  graded_log?: GradedLogRow[];
  quintile_outcome?: QuintileOutcome[];
  equity_series?: EquityPoint[];
}

export interface HealthData {
  status: string | null;
  blocking?: boolean;
  warnings?: string[];
  market_regime?: { vix_level: number | null; regime: string | null };
  feature_drift?: { features_above_threshold?: string[] };
  [key: string]: unknown;
}

export interface StockHistoryRow {
  decision_date: string;
  rank: number | null;
  champion_score: number | null;
  signal: string | null;
  target_portfolio_weight: number | null;
  r_raw_h20: number | null;
  y_excess_h20: number | null;
  resolved: boolean | null;
  [key: string]: unknown;
}

export interface StockData {
  symbol: string;
  decision_date: string | null;
  today: Record<string, unknown> | null;
  shadow_history: StockHistoryRow[];
}

export type Variant = 'a' | 'b';
