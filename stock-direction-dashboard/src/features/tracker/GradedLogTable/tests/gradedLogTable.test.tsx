import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { GradedLogTable } from '../GradedLogTable';
import type { GradedLogRow } from '../gradedLogTable.types';

const rows: GradedLogRow[] = [
  {
    decision_date: '2026-12-04', horizon: 5, symbol: 'TCS', signal: 'RISE',
    score: 2.1, actual_return_pct: 1.4, outcome: 'Hit',
    verdict: 'Clean Bullish', top_driver: 'Pullback from 52W high',
  },
  {
    decision_date: '2026-12-04', horizon: 5, symbol: 'INFY', signal: 'RISE',
    score: 1.2, actual_return_pct: -0.8, outcome: 'Miss',
    reason: 'SECTOR_MACRO_WAVE',
    why: 'Its sector fell 2.4% with it — the call fought a market wave.',
  },
];

describe('GradedLogTable', () => {
  it('renders formatted dates, outcomes and Why reasons', () => {
    render(<GradedLogTable rows={rows} />);
    expect(screen.getAllByText('Dec 4, 2026').length).toBe(2);
    expect(screen.getByText('Correct')).toBeInTheDocument();
    expect(screen.getByText('Wrong')).toBeInTheDocument();
    expect(screen.getByText(/Sector Wave/)).toBeInTheDocument();
  });

  it('filters to wrong only', async () => {
    render(<GradedLogTable rows={rows} />);
    await userEvent.click(screen.getByRole('tab', { name: 'Wrong Only' }));
    expect(screen.queryByText('TCS')).not.toBeInTheDocument();
    expect(screen.getByText('INFY')).toBeInTheDocument();
  });

  it('click-to-inspect shows predicted vs actual', async () => {
    render(<GradedLogTable rows={rows} />);
    await userEvent.click(screen.getByText('INFY'));
    expect(screen.getByText(/Predicted Rise \(\+1\.20\)/)).toBeInTheDocument();
    expect(screen.getAllByText(/fought a market wave/).length).toBeGreaterThanOrEqual(1);
  });
});
