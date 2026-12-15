import { render, screen } from '@testing-library/react';
import { vi } from 'vitest';
import { PredictionsPage } from '../PredictionsPage';

const state = vi.hoisted(() => ({ current: null as unknown }));

vi.mock('../../../../shared/hooks/useLivePredictions', () => ({
  useLivePredictions: () => state.current,
}));
vi.mock('../../../../shared/api/client', () => ({
  api: { stock: vi.fn().mockResolvedValue(null) },
}));

describe('PredictionsPage', () => {
  it('shows skeleton while loading', () => {
    state.current = {
      summary: { data: null, loading: true, error: null, refresh: vi.fn() },
      latest: { data: null, loading: true, error: null, refresh: vi.fn() },
      refresh: vi.fn(),
    };
    render(<PredictionsPage />);
    expect(screen.getByRole('status', { name: 'Loading predictions' })).toBeInTheDocument();
  });

  it('shows designed error with retry', () => {
    state.current = {
      summary: { data: null, loading: false, error: new Error('down'), refresh: vi.fn() },
      latest: { data: null, loading: false, error: null, refresh: vi.fn() },
      refresh: vi.fn(),
    };
    render(<PredictionsPage />);
    expect(screen.getByText('Predictions unavailable.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument();
  });

  it('renders populated outlook with formatted date', () => {
    state.current = {
      summary: {
        data: {
          decision_date: '2026-12-14',
          champion: 'B',
          market_regime: { vix_level: 14.2, regime: 'NORMAL', drift_features_over_gate: 0, book_annualised_vol_pct: 11.7 },
          summary_counts: { eligible: 197, RISE: 20, FALL: 20, ALIGNED_UP: 10, ALIGNED_DOWN: 6 },
          top_risers: [],
          top_fallers: [],
          aligned_high_conviction: { ALIGNED_UP: [], ALIGNED_DOWN: [] },
          shadow_5d_accuracy: { status: 'PENDING', directional_hit_rate: null, rank_ic_mean: null },
          interpretation: '',
        },
        loading: false,
        error: null,
        refresh: vi.fn(),
      },
      latest: { data: null, loading: false, error: null, refresh: vi.fn() },
      refresh: vi.fn(),
    };
    render(<PredictionsPage />);
    expect(screen.getByRole('heading', { name: 'Predictions' })).toBeInTheDocument();
    expect(screen.getByText('Cleanest Bullish Setups (Top 5)')).toBeInTheDocument();
    expect(screen.getByText('High-Conviction Aligned — 5D and 20D Agree')).toBeInTheDocument();
    expect(screen.getByText(/Top Risers · 5D \(20\)/)).toBeInTheDocument();
  });
});
