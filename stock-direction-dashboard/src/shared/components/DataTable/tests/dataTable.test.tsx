import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { vi } from 'vitest';
import { DataTable } from '../DataTable';

interface Row {
  symbol: string;
  score: number;
}

const rows: Row[] = [
  { symbol: 'BBB', score: 1 },
  { symbol: 'AAA', score: 3 },
];

describe('DataTable', () => {
  it('renders rows and sorted order on header click', async () => {
    render(
      <DataTable<Row>
        columns={[
          { key: 'symbol', label: 'Symbol' },
          { key: 'score', label: 'Score', sortable: true, sortValue: (r) => r.score },
        ]}
        rows={rows}
        rowKey={(r) => r.symbol}
      />,
    );
    await userEvent.click(screen.getByRole('button', { name: /Sort by Score/ }));
    const bodyRows = screen.getAllByRole('row');
    expect(bodyRows[1]).toHaveTextContent('BBB');
    expect(bodyRows[2]).toHaveTextContent('AAA');
  });

  it('shows empty state and fires row click', async () => {
    const onClick = vi.fn();
    const { rerender } = render(
      <DataTable<Row> columns={[{ key: 'symbol', label: 'Symbol' }]} rows={[]} rowKey={(r) => r.symbol} emptyTitle="None yet" />,
    );
    expect(screen.getByText('None yet')).toBeInTheDocument();
    rerender(
      <DataTable<Row>
        columns={[{ key: 'symbol', label: 'Symbol' }]}
        rows={rows}
        rowKey={(r) => r.symbol}
        onRowClick={onClick}
      />,
    );
    await userEvent.click(screen.getByText('AAA'));
    expect(onClick).toHaveBeenCalledWith(expect.objectContaining({ symbol: 'AAA' }));
  });
});
