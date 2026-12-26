import { render, screen } from '@testing-library/react';
import { vi } from 'vitest';
import { TrackerPage } from '../TrackerPage';

const state = vi.hoisted(() => ({ current: null as unknown }));

vi.mock('../../../../shared/hooks/useShadowTracker', () => ({
  useShadowTracker: () => state.current,
}));

describe('TrackerPage', () => {
  it('shows pending KPIs and pending equity card before cohorts grade', () => {
    state.current = {
      postMortem: { data: null, loading: false, error: null, refresh: vi.fn() },
      shadow: {
        data: {
          status: 'PENDING',
          ledger_rows: 394,
          resolved_rows: 0,
          pending_rows: 394,
          resolved_rows_h5: 197,
          pending_rows_h5: 197,
          distinct_decision_dates: 2,
          realised: { rank_ic_mean: null },
          realised_h5: { rank_ic_mean: null, directional_hit_rate: null },
          paper_equity: [],
          paper_cagr: null,
          paper_bench_cagr: null,
          per_day: [],
          per_day_h5: [],
          note: null,
          next_resolution_date: '2027-01-04',
          graded_log: [],
          quintile_outcome: [],
          equity_series: [],
        },
        loading: false,
        error: null,
        refresh: vi.fn(),
      },
      refresh: vi.fn(),
    };
    render(<TrackerPage />);
    expect(screen.getByText('Cumulative 5D Realized Rank IC')).toBeInTheDocument();
    expect(screen.getByText(/Next resolution: Jan 4, 2027/)).toBeInTheDocument();
    expect(screen.getByText('No graded predictions match')).toBeInTheDocument();
  });
});
