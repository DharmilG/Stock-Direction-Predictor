import { render, screen } from '@testing-library/react';
import { vi } from 'vitest';
import { StockDetailDrawer } from '../StockDetailDrawer';
import type { DrawerSubject } from '../stockDetailDrawer.types';

const subject: DrawerSubject = {
  symbol: 'TCS',
  sector: 'IT',
  lastClose: 2750,
  score5d: 2.76,
  score20d: 1.92,
  rank5d: 1,
  rank20d: 3,
  signal5d: 'RISE',
  weight: 0.064,
  drivers: [
    { feature: 'ret_5d_vol', contribution: 0.42, direction: 'bullish' },
    { feature: 'dist_from_52w_high', contribution: -0.31, direction: 'bearish' },
  ],
  flowTag: 'JUSTIFIED_UP',
  catalyst: null,
};

describe('StockDetailDrawer', () => {
  it('renders scores, drivers split by sign, and formatted close', () => {
    render(<StockDetailDrawer subject={subject} onClose={vi.fn()} />);
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(screen.getByText('₹2,750.00')).toBeInTheDocument();
    expect(screen.getByText('5-day momentum')).toBeInTheDocument();
    expect(screen.getByText('Pullback from 52W high')).toBeInTheDocument();
    expect(screen.queryByText(/ret_5d_vol/)).not.toBeInTheDocument();
  });

  it('shows attribution empty state when no drivers stored', () => {
    render(
      <StockDetailDrawer
        subject={{ ...subject, drivers: [] }}
        onClose={vi.fn()}
      />,
    );
    expect(screen.getByText('No attribution stored')).toBeInTheDocument();
  });

  it('renders nothing open when subject is null', () => {
    render(<StockDetailDrawer subject={null} onClose={vi.fn()} />);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
});
