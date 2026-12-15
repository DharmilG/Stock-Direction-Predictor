import { render, screen } from '@testing-library/react';
import { ScoreOutcomeChart } from '../ScoreOutcomeChart';

describe('ScoreOutcomeChart', () => {
  it('shows pending empty state', () => {
    render(<ScoreOutcomeChart quintiles={[]} />);
    expect(screen.getByText(/no graded quintiles yet/i)).toBeInTheDocument();
  });

  it('renders quintile bars with bps labels', () => {
    render(
      <ScoreOutcomeChart
        quintiles={[
          { quintile: 1, rows: 40, mean_excess_bps: -120 },
          { quintile: 5, rows: 40, mean_excess_bps: 180 },
        ]}
      />,
    );
    expect(screen.getByText('Q1')).toBeInTheDocument();
    expect(screen.getByText('−120.0 bps')).toBeInTheDocument();
    expect(screen.getByText('+180.0 bps')).toBeInTheDocument();
  });
});
