import { render, screen } from '@testing-library/react';
import { Badge } from '../Badge';

describe('Badge', () => {
  it('renders children with tone class and title', () => {
    render(<Badge tone="rise" title="hint">Justified Up</Badge>);
    const el = screen.getByText('Justified Up');
    expect(el).toHaveClass('badge-rise');
    expect(el).toHaveAttribute('title', 'hint');
  });

  it('defaults to the neutral tone', () => {
    render(<Badge>Neutral Flow</Badge>);
    expect(screen.getByText('Neutral Flow')).toHaveClass('badge');
  });
});
