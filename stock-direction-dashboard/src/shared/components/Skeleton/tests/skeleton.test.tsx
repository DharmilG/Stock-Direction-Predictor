import { render, screen } from '@testing-library/react';
import { Skeleton } from '../Skeleton';

describe('Skeleton', () => {
  it('announces loading and renders rows', () => {
    render(<Skeleton rows={4} />);
    expect(screen.getByRole('status', { name: 'Loading' })).toBeInTheDocument();
    expect(document.querySelectorAll('.skeleton')).toHaveLength(4);
  });
});
