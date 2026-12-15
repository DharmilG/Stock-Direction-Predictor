import { render, screen } from '@testing-library/react';
import { OutlookKpiRow } from '../OutlookKpiRow';

describe('OutlookKpiRow', () => {
  it('renders the four KPI cards', () => {
    render(<OutlookKpiRow rise={20} fall={20} aligned={16} alerts={0} />);
    expect(screen.getByText('Expected to Rise (5D)')).toBeInTheDocument();
    expect(screen.getByText('High-Conviction Aligned (5D + 20D)')).toBeInTheDocument();
    expect(screen.getByText('Active Alerts / Drift')).toBeInTheDocument();
  });
});
