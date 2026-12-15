import { render, screen } from '@testing-library/react';
import { KpiCard } from '../KpiCard';

describe('KpiCard', () => {
  it('renders label, value and hint', () => {
    render(<KpiCard label="Expected to Rise (5D)" value="20" hint="Top decile" />);
    expect(screen.getByText('Expected to Rise (5D)')).toBeInTheDocument();
    expect(screen.getByText('20')).toBeInTheDocument();
    expect(screen.getByText('Top decile')).toBeInTheDocument();
  });

  it('colors rise values', () => {
    render(<KpiCard label="Rise" value="+2.76" tone="rise" />);
    expect(screen.getByText('+2.76')).toHaveClass('pos');
  });
});
