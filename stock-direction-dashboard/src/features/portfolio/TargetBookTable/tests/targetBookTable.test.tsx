import { render, screen } from '@testing-library/react';
import { TargetBookTable } from '../TargetBookTable';
import type { PredictionRow } from '../../../../shared/types/domain';

const row: PredictionRow = {
  symbol: 'IREDA',
  sector: 'Finance',
  champion_score: 1.84,
  rank: 4,
  percentile: 0.98,
  signal: 'UP',
  target_portfolio_weight: 0.064,
  score_5d: null,
  rank_5d: null,
  signal_5d: null,
  alignment: null,
  last_close: 180.5,
  drivers: [],
};

describe('TargetBookTable', () => {
  it('renders weight as percent and filters zero-weight rows', () => {
    render(
      <TargetBookTable
        rows={[row, { ...row, symbol: 'ZERO', target_portfolio_weight: 0 }]}
        onSelectSymbol={() => undefined}
      />,
    );
    expect(screen.getByText('6.4%')).toBeInTheDocument();
    expect(screen.queryByText('ZERO')).not.toBeInTheDocument();
  });
});
