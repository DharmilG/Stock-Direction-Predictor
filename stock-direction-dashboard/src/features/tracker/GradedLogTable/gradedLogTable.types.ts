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

export interface GradedLogTableProps {
  rows: GradedLogRow[];
}
