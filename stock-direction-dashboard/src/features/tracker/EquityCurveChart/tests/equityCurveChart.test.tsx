import { render, screen } from '@testing-library/react';
import { EquityCurveChart } from '../EquityCurveChart';

describe('EquityCurveChart', () => {
  it('shows pending card with formatted next resolution date', () => {
    render(<EquityCurveChart series={[]} nextResolutionDate="2027-01-04" />);
    expect(screen.getByText(/Next resolution: Jan 4, 2027/)).toBeInTheDocument();
  });

  it('renders lines when series exists', () => {
    render(
      <EquityCurveChart
        series={[
          { date: '2026-12-04', paper_cum_pct: 1.2, ew200_cum_pct: 0.4, nifty50_cum_pct: 0.2 },
          { date: '2026-12-07', paper_cum_pct: 2.1, ew200_cum_pct: 0.9, nifty50_cum_pct: 0.5 },
        ]}
        nextResolutionDate={null}
      />,
    );
    expect(screen.getByRole('img', { name: /Cumulative paper return/ })).toBeInTheDocument();
    expect(screen.getByText('Live Shadow Paper Portfolio')).toBeInTheDocument();
  });
});
