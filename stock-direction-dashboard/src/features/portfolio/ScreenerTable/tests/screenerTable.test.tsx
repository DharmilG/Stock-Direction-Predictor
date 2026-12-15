import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ScreenerTable } from '../ScreenerTable';
import type { PredictionRow } from '../../../../shared/types/domain';

function row(symbol: string, sector: string, signal: string): PredictionRow {
  return {
    symbol, sector, champion_score: 1, rank: 1, percentile: 0.9, signal: 'UP',
    target_portfolio_weight: 0, score_5d: 1.5, rank_5d: 1, signal_5d: signal,
    alignment: 'ALIGNED_UP', last_close: 100, drivers: [],
  };
}

describe('ScreenerTable', () => {
  it('filters by search text', async () => {
    render(
      <ScreenerTable
        rows={[row('TCS', 'IT', 'RISE'), row('RELIANCE', 'Energy', 'FALL')]}
        onSelectSymbol={() => undefined}
      />,
    );
    await userEvent.type(screen.getByLabelText('Search by symbol or sector'), 'tcs');
    expect(screen.getByText('TCS')).toBeInTheDocument();
    expect(screen.queryByText('RELIANCE')).not.toBeInTheDocument();
  });

  it('filters by signal', async () => {
    render(
      <ScreenerTable
        rows={[row('TCS', 'IT', 'RISE'), row('RELIANCE', 'Energy', 'FALL')]}
        onSelectSymbol={() => undefined}
      />,
    );
    await userEvent.selectOptions(screen.getByLabelText('Filter by 5-day signal'), 'FALL');
    expect(screen.queryByText('TCS')).not.toBeInTheDocument();
    expect(screen.getByText('RELIANCE')).toBeInTheDocument();
  });
});
