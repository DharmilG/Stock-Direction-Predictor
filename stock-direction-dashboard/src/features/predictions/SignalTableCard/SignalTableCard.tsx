import { Badge } from '../../../shared/components/Badge/Badge';
import { Card } from '../../../shared/components/Card/Card';
import { DataTable } from '../../../shared/components/DataTable/DataTable';
import type { SummaryRow } from '../../../shared/types/domain';
import { driverLabel } from '../../../shared/utils/driverLabels';
import { formatInr, formatScore, scoreClass } from '../../../shared/utils/format';
import { CatalystPill, FlowTagPill } from '../ContextPills/ContextPills';
import { SetupVerdict } from '../SetupVerdict/SetupVerdict';
import type { SignalTableCardProps } from './signalTableCard.types';
import { signalTableClasses } from './signalTableCard.styles';

export function SignalTableCard({ title, eyebrow, rows, countLabel, emptyTitle, side, onSelectSymbol }: SignalTableCardProps) {
  const maxAbs = Math.max(1, ...rows.map((r) => Math.abs(r.score_5d ?? 0)));
  return (
    <Card title={title} eyebrow={eyebrow} flush actions={<Badge>{countLabel}</Badge>}>
      <DataTable<SummaryRow>
        ariaLabel={title}
        columns={[
          {
            key: 'rank_5d', label: '#', align: 'right', sortable: true,
            sortValue: (r) => r.rank_5d,
            render: (r) => <span className="num">{r.rank_5d ?? '—'}</span>,
          },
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
            key: 'score_5d', label: '5D Strength', align: 'right', sortable: true,
            sortValue: (r) => r.score_5d,
            render: (r) => (
              <span className="strength-cell">
                <span className={`num ${scoreClass(r.score_5d)}`}>{formatScore(r.score_5d)}</span>
                <span className="strength-bar" aria-hidden="true">
                  <span
                    className="strength-fill"
                    style={{ width: `${Math.min(100, (Math.abs(r.score_5d ?? 0) / maxAbs) * 100)}%` }}
                  />
                </span>
              </span>
            ),
          },
          {
            key: 'verdict', label: 'Verdict',
            render: (r) => (
              <SetupVerdict
                alignment={r.alignment}
                flowTag={r.flow_tag}
                catalystDirection={r.catalyst_context?.direction ?? null}
                side={r.signal_5d === 'FALL' ? 'fall' : side}
              />
            ),
          },
          { key: 'flow_tag', label: 'Flow', render: (r) => <FlowTagPill tag={r.flow_tag} /> },
          { key: 'catalyst_context', label: 'News (Kev-4B)', render: (r) => <CatalystPill ctx={r.catalyst_context} /> },
          {
            key: 'top_driver', label: 'Top Driver',
            render: (r) => (
              <span className={signalTableClasses.driver}>
                {r.top_driver ? driverLabel(r.top_driver.feature) : '—'}
              </span>
            ),
          },
        ]}
        rows={rows}
        rowKey={(r) => `${r.symbol}-${r.rank_5d ?? ''}`}
        emptyTitle={emptyTitle}
        emptyDetail="The next daily run will populate this list."
        onRowClick={(r) => onSelectSymbol(r)}
      />
    </Card>
  );
}
