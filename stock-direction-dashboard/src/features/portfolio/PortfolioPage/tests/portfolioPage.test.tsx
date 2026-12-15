import { render, screen } from '@testing-library/react';
import { vi } from 'vitest';
import { PortfolioPage } from '../PortfolioPage';

const portfolioState = vi.hoisted(() => ({
  current: null as unknown,
}));

vi.mock('../../../../shared/hooks/usePortfolio', () => ({
  usePortfolio: () => portfolioState.current,
}));
vi.mock('../../../../shared/api/client', () => ({
  api: { stock: vi.fn().mockResolvedValue(null) },
}));

describe('PortfolioPage', () => {
  it('shows skeleton while loading', () => {
    portfolioState.current = {
      portfolio: { data: null, loading: true, error: null, refresh: vi.fn() },
      latest: { data: null, loading: true, error: null, refresh: vi.fn() },
      refresh: vi.fn(),
    };
    render(<PortfolioPage />);
    expect(screen.getByRole('status', { name: 'Loading portfolio' })).toBeInTheDocument();
  });

  it('shows designed error state with retry', () => {
    portfolioState.current = {
      portfolio: { data: null, loading: false, error: new Error('API down'), refresh: vi.fn() },
      latest: { data: null, loading: false, error: null, refresh: vi.fn() },
      refresh: vi.fn(),
    };
    render(<PortfolioPage />);
    expect(screen.getByText('Portfolio unavailable.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument();
  });
});
