import { useMemo, useState } from 'react';
import { Card } from '../../../shared/components/Card/Card';
import { DataTable } from '../../../shared/components/DataTable/DataTable';
import { ALIGNMENT_LABELS, SIGNAL_LABELS } from '../../../shared/constants/copy';
import type { PredictionRow } from '../../../shared/types/domain';
import { driverLabel } from '../../../shared/utils/driverLabels';
import { formatInr, formatPct, formatScore, scoreClass } from '../../../shared/utils/format';
import { CatalystPill, FlowTagPill } from '../../predictions/ContextPills/ContextPills';
import type { ScreenerTableProps } from './screenerTable.types';
import { screenerClasses } from './screenerTable.styles';

type SignalFilter = 'all' | 'RISE' | 'NEUTRAL' | 'FALL';

export function ScreenerTable({ rows, onSelectSymbol }: ScreenerTableProps) {
  const [query, setQuery] = useState('');
  const [signal, setSignal] = useState<SignalFilter>('all');
  const [alignment, setAlignment] = useState('all');

  const filtered = useMemo(() => {
    const q = query.trim().toUpperCase();
    return rows.filter((r) => {
      if (q && !r.symbol.toUpperCase().includes(q) && !(r.sector ?? '').toUpperCase().includes(q)) return false;
      if (signal !== 'all') {
        const s = r.signal_5d ?? r.signal;
        const wanted = signal === 'NEUTRAL' ? ['NEUTRAL', 'FLAT'] : [signal];
        if (!s || !wanted.includes(s)) return false;
      }
      if (alignment !== 'all' && r.alignment !== alignment) return false;
      return true;
    });
  }, [rows, query, signal, alignment]);

  return (
    <Card
      title="Full NIFTY 200 Screener"
      eyebrow={`${filtered.length} of ${rows.length} eligible names`}
      flush
      actions={
        <div className={screenerClasses.toolbar}>
          <input
            className={screenerClasses.input}
            type="search"
            aria-label="Search by symbol or sector"
            placeholder="Search symbol or sector"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <select
            className={screenerClasses.select}
            aria-label="Filter by 5-day signal"
            value={signal}
            onChange={(e) => setSignal(e.target.value as SignalFilter)}
          >
            <option value="all">All Signals</option>
            <option value="RISE">Rise</option>
            <option value="NEUTRAL">Neutral</option>
            <option value="FALL">Fall</option>
          </select>
          <select
            className={screenerClasses.select}
            aria-label="Filter by alignment"
            value={alignment}
            onChange={(e) => setAlignment(e.target.value)}
          >
            <option value="all">All Alignments</option>
            {Object.entries(ALIGNMENT_LABELS).map(([value, label]) => (
              <option key={value} value={value}>{label}</option>
            ))}
          </select>
        </div>
      }
    >
      <DataTable<PredictionRow>
        ariaLabel="Full NIFTY 200 Screener"
        columns={[
          {
            key: 'rank', label: '#', align: 'right', sortable: true,
            sortValue: (r) => r.rank,
            render: (r) => <span className="num">{r.rank ?? '—'}</span>,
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
            key: 'last_close', label: 'Last Close', align: 'right',
            render: (r) => <span className="num">{formatInr(r.last_close)}</span>,
          },
          {
            key: 'score_5d', label: '5D Score', align: 'right', sortable: true,
            sortValue: (r) => r.score_5d,
            render: (r) => <span className={`num ${scoreClass(r.score_5d)}`}>{formatScore(r.score_5d)}</span>,
          },
          {
            key: 'signal_5d', label: '5D Signal',
            render: (r) => {
              const s = r.signal_5d ?? r.signal;
              const dot = s === 'RISE' || s === 'UP' ? 'dot-green' : s === 'FALL' || s === 'DOWN' ? 'dot-red' : '';
              return (
                <span className="dot-label">
                  <span className={`dot ${dot}`} aria-hidden="true" />
                  {SIGNAL_LABELS[s ?? ''] ?? s ?? '—'}
                </span>
              );
            },
          },
          {
            key: 'alignment', label: '5D + 20D',
            render: (r) => {
              const dot =
                r.alignment === 'ALIGNED_UP'
                  ? 'dot-green'
                  : r.alignment === 'ALIGNED_DOWN'
                    ? 'dot-red'
                    : '';
              return (
                <span className="dot-label">
                  <span className={`dot ${dot}`} aria-hidden="true" />
                  {ALIGNMENT_LABELS[r.alignment ?? ''] ?? r.alignment ?? '—'}
                </span>
              );
            },
          },
          {
            key: 'top_driver', label: 'Top Driver',
            render: (r) => {
              const d = (r.drivers ?? [])[0] ?? (r.h5_top_drivers ?? [])[0];
              return <span className="driver-cell">{d ? driverLabel(d.feature) : '—'}</span>;
            },
          },
          {
            key: 'champion_score', label: '20D Score', align: 'right', sortable: true,
            sortValue: (r) => r.champion_score,
            render: (r) => <span className={`num ${scoreClass(r.champion_score)}`}>{formatScore(r.champion_score)}</span>,
          },
          {
            key: 'target_portfolio_weight', label: 'Weight', align: 'right',
            render: (r) => (
              <span className="num">{(r.target_portfolio_weight ?? 0) > 0 ? formatPct(r.target_portfolio_weight) : '—'}</span>
            ),
          },
          { key: 'flow_tag', label: 'Flow', render: (r) => <FlowTagPill tag={r.flow_tag} /> },
          { key: 'catalyst_context', label: 'Kev-4B', render: (r) => <CatalystPill ctx={r.catalyst_context} /> },
        ]}
        rows={filtered}
        rowKey={(r) => `${r.symbol}-${r.rank ?? ''}`}
        emptyTitle="No names match the filters"
        emptyDetail="Clear the search or widen the signal and alignment filters."
        onRowClick={onSelectSymbol}
      />
    </Card>
  );
}
