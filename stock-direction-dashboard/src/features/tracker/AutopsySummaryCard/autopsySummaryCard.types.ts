export interface AutopsySummary {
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

export interface AutopsySummaryCardProps {
  summary: AutopsySummary;
  variantLabel: string;
}
