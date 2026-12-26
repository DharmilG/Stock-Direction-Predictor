import { render, screen } from '@testing-library/react';
import { AutopsySummaryCard } from '../AutopsySummaryCard';
import type { AutopsySummary } from '../autopsySummaryCard.types';

const summary: AutopsySummary = {
  total_resolved_active: 80,
  correct_count: 45,
  wrong_count: 35,
  hit_rate_pct: 56.25,
  all_days_hit_rate_pct: 56.25,
  normal_days_hit_rate_pct: 60.0,
  shock_days_rows: 4,
  rank_ic: 0.1437,
  mean_hit_return_bps: 210.5,
  mean_miss_return_bps: -140.2,
  miss_reason_counts: {
    POST_SIGNAL_FILING_SHOCK: 4,
    SECTOR_MACRO_WAVE: 9,
    IGNORED_CONTEXT_WARNING: 7,
    SLOW_BLEED_OR_REBOUND_FAIL: 10,
    MARKET_NOISE: 5,
  },
  verdict_breakdown: {
    clean_vs_strong: { rows: 40, correct: 28, hit_rate_pct: 70 },
    warned: { rows: 20, correct: 8, hit_rate_pct: 40 },
    other: { rows: 20, correct: 9, hit_rate_pct: 45 },
  },
};

describe('AutopsySummaryCard', () => {
  it('shows exact correct/wrong and all-vs-normal hit rates', () => {
    render(<AutopsySummaryCard summary={summary} variantLabel="Variant A" />);
    expect(screen.getByText('45 Correct / 35 Wrong')).toBeInTheDocument();
    expect(screen.getByText('56.3%')).toBeInTheDocument();
    expect(screen.getByText('60.0%')).toBeInTheDocument();
    expect(screen.getByText('Driver Failure')).toBeInTheDocument();
    expect(screen.getByText('Post-Signal News')).toBeInTheDocument();
  });

  it('shows empty state with zero resolved', () => {
    render(
      <AutopsySummaryCard
        summary={{ ...summary, total_resolved_active: 0, correct_count: 0, wrong_count: 0, miss_reason_counts: {} }}
        variantLabel="Variant B"
      />,
    );
    expect(screen.getByText('No graded active predictions yet')).toBeInTheDocument();
  });
});
