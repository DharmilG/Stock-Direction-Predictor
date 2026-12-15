import { render, screen } from '@testing-library/react';
import { RollingIcChart } from '../RollingIcChart';

describe('RollingIcChart', () => {
  it('shows pending empty state', () => {
    render(<RollingIcChart points={[]} />);
    expect(screen.getByText(/no 5-day cohort graded yet/i)).toBeInTheDocument();
  });

  it('renders bars for graded dates', () => {
    render(<RollingIcChart points={[{ date: '2026-12-14', n: 197, rank_ic: 0.0943 }]} />);
    expect(screen.getByRole('img', { name: /Realized 5-day Rank IC/ })).toBeInTheDocument();
    expect(screen.getAllByText('Dec 14, 2026').length).toBeGreaterThanOrEqual(1);
  });
});
