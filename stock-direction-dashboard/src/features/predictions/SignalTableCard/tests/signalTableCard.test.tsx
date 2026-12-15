import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { vi } from 'vitest';
import type { SummaryRow } from '../../../../shared/types/domain';
import { SignalTableCard } from '../SignalTableCard';

const row: SummaryRow = {
  symbol: 'TCS',
  sector: 'IT',
  last_close: 2750,
  score_5d: 2.76,
  rank_5d: 1,
  signal_5d: 'RISE',
  alignment: 'ALIGNED_UP',
  rank_20d: 3,
  top_driver: { feature: 'ret_5d_vol', contribution: 0.42, direction: 'bullish' },
  flow_tag: 'JUSTIFIED_UP',
  catalyst_context: null,
};

describe('SignalTableCard', () => {
  it('renders formatted row and opens detail on symbol click', async () => {
    const onSelect = vi.fn();
    render(
      <SignalTableCard
        title="Top Likely to Rise (Next 5 Sessions)"
        eyebrow="5-Day Outlook"
        rows={[row]}
        countLabel="20 names"
        emptyTitle="No risers"
        side="rise"
        onSelectSymbol={onSelect}
      />,
    );
    expect(screen.getByText('₹2,750.00')).toBeInTheDocument();
    expect(screen.getByText('+2.76')).toBeInTheDocument();
    expect(screen.getByText('Clean Bullish')).toBeInTheDocument();
    expect(screen.queryByText(/ret_5d_vol/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Open TCS detail' }));
    expect(onSelect).toHaveBeenCalledWith(row);
  });

  it('shows designed empty state', () => {
    render(
      <SignalTableCard
        title="Top Likely to Rise (Next 5 Sessions)"
        eyebrow="5-Day Outlook"
        rows={[]}
        countLabel="0 names"
        emptyTitle="No risers"
        side="rise"
        onSelectSymbol={() => undefined}
      />,
    );
    expect(screen.getByText('No risers')).toBeInTheDocument();
  });
});
