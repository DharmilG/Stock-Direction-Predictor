import { useMemo, useState } from 'react';
import { Card } from '../../../shared/components/Card/Card';
import { DataTable } from '../../../shared/components/DataTable/DataTable';
import { Tabs } from '../../../shared/components/Tabs/Tabs';
import { SIGNAL_LABELS } from '../../../shared/constants/copy';
import type { GradedLogRow } from '../../../shared/types/domain';
import { formatDate, formatPctValue, formatScore, scoreClass } from '../../../shared/utils/format';
import type { GradedLogTableProps } from './gradedLogTable.types';
import { gradedLogClasses } from './gradedLogTable.styles';

type HorizonFilter = 'all' | '5' | '20';

export function GradedLogTable({ rows }: GradedLogTableProps) {
  const [horizon, setHorizon] = useState<HorizonFilter>('all');
  const [query, setQuery] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toUpperCase();
    return rows.filter((r) => {
      if (horizon !== 'all' && r.horizon !== Number(horizon)) return false;
      if (q && !r.symbol.toUpperCase().includes(q)) return false;
      return true;
    });
  }, [rows, horizon, query]);

  return (
    <Card
      title="Graded Predictions Log"
      eyebrow={`${filtered.length} resolved predictions`}
      flush
      actions={
        <div className={gradedLogClasses.toolbar}>
          <Tabs<HorizonFilter>
            ariaLabel="Horizon filter"
            options={[
              { value: 'all', label: 'All Horizons' },
              { value: '5', label: '5D' },
              { value: '20', label: '20D' },
            ]}
            value={horizon}
            onChange={setHorizon}
          />
          <input
            className={gradedLogClasses.input}
            type="search"
            aria-label="Search graded log by symbol"
            placeholder="Search symbol"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
      }
    >
      <DataTable<GradedLogRow>
        ariaLabel="Graded predictions log"
        columns={[
          {
            key: 'decision_date', label: 'Decision Date', sortable: true,
            sortValue: (r) => r.decision_date,
            render: (r) => formatDate(r.decision_date),
          },
          {
            key: 'horizon', label: 'Horizon', align: 'right',
            render: (r) => <span className="num">{r.horizon}D</span>,
          },
          { key: 'symbol', label: 'Symbol', render: (r) => <strong>{r.symbol}</strong> },
          {
            key: 'signal', label: 'Predicted Signal',
            render: (r) => {
              const dot = r.signal === 'RISE' || r.signal === 'UP' ? 'dot-green' : r.signal === 'FALL' || r.signal === 'DOWN' ? 'dot-red' : '';
              return (
                <span className="dot-label">
                  <span className={`dot ${dot}`} aria-hidden="true" />
                  {SIGNAL_LABELS[r.signal ?? ''] ?? r.signal ?? '—'}
                </span>
              );
            },
          },
          {
            key: 'score', label: 'Predicted Score', align: 'right',
            render: (r) => <span className={`num ${scoreClass(r.score)}`}>{formatScore(r.score)}</span>,
          },
          {
            key: 'actual_return_pct', label: 'Actual Return', align: 'right',
            render: (r) => (
              <span className={`num ${scoreClass(r.actual_return_pct)}`}>
                {formatPctValue(r.actual_return_pct)}
              </span>
            ),
          },
          {
            key: 'outcome', label: 'Outcome',
            render: (r) =>
              r.outcome ? (
                <span className="dot-label">
                  <span className={`dot ${r.outcome === 'Hit' ? 'dot-green' : 'dot-red'}`} aria-hidden="true" />
                  {r.outcome}
                </span>
              ) : (
                <span className="muted">No Call</span>
              ),
          },
        ]}
        rows={filtered}
        rowKey={(r) => `${r.decision_date}-${r.horizon}-${r.symbol}`}
        emptyTitle="No graded predictions yet"
        emptyDetail="Resolved rows appear here once their horizon has traded."
      />
    </Card>
  );
}
