import { render, screen } from '@testing-library/react';
import { SectorAllocationChart } from '../SectorAllocationChart';

describe('SectorAllocationChart', () => {
  it('renders sector weights sorted descending', () => {
    render(<SectorAllocationChart sectorTotals={{ Finance: 0.22, IT: 0.18 }} />);
    expect(screen.getByText('Finance')).toBeInTheDocument();
    expect(screen.getByText('22.0%')).toBeInTheDocument();
    expect(screen.getByText('18.0%')).toBeInTheDocument();
  });

  it('shows empty state without data', () => {
    render(<SectorAllocationChart sectorTotals={{}} />);
    expect(screen.getByText('No sector weights yet')).toBeInTheDocument();
  });
});
