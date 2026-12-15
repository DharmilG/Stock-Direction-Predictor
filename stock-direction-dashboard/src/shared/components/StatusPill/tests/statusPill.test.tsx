import { render, screen } from '@testing-library/react';
import { StatusPill } from '../StatusPill';

describe('StatusPill', () => {
  it('renders label with tone class', () => {
    render(<StatusPill label="Paper Mode" tone="ok" />);
    const el = screen.getByText('Paper Mode');
    expect(el).toBeInTheDocument();
    expect(el).toHaveClass('badge-rise');
  });
});
