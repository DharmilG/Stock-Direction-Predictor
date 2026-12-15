import { Card } from '../../../shared/components/Card/Card';
import { DataTable } from '../../../shared/components/DataTable/DataTable';
import type { PredictionRow } from '../../../shared/types/domain';
import { driverLabel } from '../../../shared/utils/driverLabels';
import { formatInr, formatPct, formatScore, scoreClass } from '../../../shared/utils/format';
import { CatalystPill, FlowTagPill } from '../../predictions/ContextPills/ContextPills';
import type { TargetBookTableProps } from './targetBookTable.types';
import { targetBookClasses, weightBarWidth } from './targetBookTable.styles';

export function TargetBookTable({ rows, onSelectSymbol }: TargetBookTableProps) {
  const held = [...rows]
    .filter((r) => (r.target_portfolio_weight ?? 0) > 0)
    .sort((a, b) => (a.rank ?? 999) - (b.rank ?? 999));
  return (
    <Card
      title="20-Day Top-15 Target Book"
      eyebrow="Paper weights · capped at 10% per name"
      flush
    >
      <DataTable<PredictionRow>
        ariaLabel="20-Day Top-15 Target Book"
        columns={[
          {
            key: 'symbol', label: 'Symbol', sortable: true,
            sortValue: (r) => r.symbol,
            render: (r) => (
              <button
                type="button"
                className="symbol-link"
                aria-label={`Open ${r.symbol} detail`}
                onClick={() => onSelectSymbol(r)}
              >
                {r.symbol}
              </button>
            ),
          },
          { key: 'sector', label: 'Sector', render: (r) => r.sector ?? '—' },
          {
            key: 'last_close', label: 'Last Close', align: 'right', sortable: true,
            sortValue: (r) => r.last_close,
            render: (r) => <span className="num">{formatInr(r.last_close)}</span>,
          },
          {
            key: 'champion_score', label: 'Score', align: 'right', sortable: true,
            sortValue: (r) => r.champion_score,
            render: (r) => <span className={`num ${scoreClass(r.champion_score)}`}>{formatScore(r.champion_score)}</span>,
          },
          {
            key: 'target_portfolio_weight', label: 'Target Weight', align: 'right', sortable: true,
            sortValue: (r) => r.target_portfolio_weight,
            render: (r) => (
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8, justifyContent: 'flex-end' }}>
                <span className="num">{formatPct(r.target_portfolio_weight)}</span>
                <span className={targetBookClasses.barTrack} style={{ width: 72 }} aria-hidden="true">
                  <span
                    className={targetBookClasses.barFill}
                    style={{ width: weightBarWidth(r.target_portfolio_weight ?? 0) }}
                  />
                </span>
              </span>
            ),
          },
          { key: 'flow_tag', label: 'Flow Justification', render: (r) => <FlowTagPill tag={r.flow_tag} /> },
          { key: 'catalyst_context', label: 'Kev-4B Catalyst', render: (r) => <CatalystPill ctx={r.catalyst_context} /> },
          {
            key: 'drivers', label: 'Top Driver',
            render: (r) => {
              const d = (r.drivers ?? [])[0];
              return <span className="driver-cell">{d ? driverLabel(d.feature) : '—'}</span>;
            },
          },
        ]}
        rows={held}
        rowKey={(r) => r.symbol}
        emptyTitle="No target book yet"
        emptyDetail="Run the daily runner to produce the Top-15 paper book."
        onRowClick={onSelectSymbol}
      />
    </Card>
  );
}
