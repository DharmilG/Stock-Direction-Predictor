import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { vi } from 'vitest';
import { Tabs } from '../Tabs';

const options = [
  { value: 'all', label: 'All Top 20' },
  { value: 'aligned', label: 'High-Conviction Aligned Only' },
];

describe('Tabs', () => {
  it('marks selected tab and fires change', async () => {
    const onChange = vi.fn();
    render(<Tabs options={options} value="all" onChange={onChange} />);
    expect(screen.getByRole('tab', { name: 'All Top 20' })).toHaveAttribute('aria-selected', 'true');
    await userEvent.click(screen.getByRole('tab', { name: /Aligned Only/ }));
    expect(onChange).toHaveBeenCalledWith('aligned');
  });

  it('arrow keys move selection', async () => {
    const onChange = vi.fn();
    render(<Tabs options={options} value="all" onChange={onChange} />);
    screen.getByRole('tab', { name: 'All Top 20' }).focus();
    await userEvent.keyboard('{ArrowRight}');
    expect(onChange).toHaveBeenCalledWith('aligned');
  });
});
