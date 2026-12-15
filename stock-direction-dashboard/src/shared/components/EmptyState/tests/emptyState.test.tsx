import { render, screen } from '@testing-library/react';
import { EmptyState } from '../EmptyState';

describe('EmptyState', () => {
  it('renders title and detail', () => {
    render(<EmptyState title="Pending" detail="Grades Jan 4, 2027" />);
    expect(screen.getByText('Pending')).toBeInTheDocument();
    expect(screen.getByText('Grades Jan 4, 2027')).toBeInTheDocument();
  });
});
