import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { GradedLogTable } from '../GradedLogTable';
import type { GradedLogRow } from '../../../../shared/types/domain';

const rows: GradedLogRow[] = [
  { decision_date: '2026-12-04', horizon: 5, symbol: 'TCS', signal: 'RISE', score: 2.1, actual_return_pct: 1.4, outcome: 'Hit' },
  { decision_date: '2026-12-04', horizon: 20, symbol: 'INFY', signal: 'UP', score: 1.2, actual_return_pct: -0.8, outcome: 'Miss' },
];

describe('GradedLogTable', () => {
  it('renders formatted dates and outcomes', () => {
    render(<GradedLogTable rows={rows} />);
    expect(screen.getAllByText('Dec 4, 2026').length).toBe(2);
    expect(screen.getByText('Hit')).toBeInTheDocument();
    expect(screen.getByText('Miss')).toBeInTheDocument();
  });

  it('filters by horizon tab', async () => {
    render(<GradedLogTable rows={rows} />);
    await userEvent.click(screen.getByRole('tab', { name: '20D' }));
    expect(screen.queryByText('TCS')).not.toBeInTheDocument();
    expect(screen.getByText('INFY')).toBeInTheDocument();
  });
});
