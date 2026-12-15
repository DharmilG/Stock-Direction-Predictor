import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { vi } from 'vitest';
import { AppShell } from '../AppShell';

describe('AppShell', () => {
  it('renders nav, formatted date, pills and refresh', async () => {
    const onNavigate = vi.fn();
    const onRefresh = vi.fn();
    render(
      <AppShell
        route="/portfolio"
        onNavigate={onNavigate}
        decisionDate="2026-12-14"
        vixLabel="VIX 14.2"
        onRefresh={onRefresh}
      >
        <p>page body</p>
      </AppShell>,
    );
    expect(screen.getByText('Dec 14, 2026')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Portfolio & Screener' })).toHaveAttribute('aria-current', 'page');
    await userEvent.click(screen.getByRole('button', { name: 'Accuracy Tracker' }));
    expect(onNavigate).toHaveBeenCalledWith('/tracker');
    await userEvent.click(screen.getByRole('button', { name: 'Refresh live data' }));
    expect(onRefresh).toHaveBeenCalled();
  });
});
