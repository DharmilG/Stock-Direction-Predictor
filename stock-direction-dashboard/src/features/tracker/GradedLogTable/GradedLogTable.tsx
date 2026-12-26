import { useMemo, useState } from 'react';
import { Card } from '../../../shared/components/Card/Card';
import { DataTable } from '../../../shared/components/DataTable/DataTable';
import { Tabs } from '../../../shared/components/Tabs/Tabs';
import { SIGNAL_LABELS } from '../../../shared/constants/copy';
import { cn } from '../../../shared/utils/cn';
import { formatDate, formatPctValue, formatScore, scoreClass } from '../../../shared/utils/format';
import type { GradedLogRow, GradedLogTableProps } from './gradedLogTable.types';
import { gradedLogClasses, REASON_LABELS, reasonDot } from './gradedLogTable.styles';

type HorizonFilter = 'all' | '5' | '20';
type OutcomeFilter = 'all' | 'correct' | 'wrong';

export function GradedLogTable({ rows }: GradedLogTableProps) {
  const [horizon, setHorizon] = useState<HorizonFilter>('all');
  const [outcome, setOutcome] = useState<OutcomeFilter>('all');
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<GradedLogRow | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toUpperCase();
    return rows.filter((r) => {
      if (horizon !== 'all' && r.horizon !== Number(horizon)) return false;
      if (outcome === 'correct' && r.outcome !== 'Hit') return false;
      if (outcome === 'wrong' && r.outcome !== 'Miss') return false;
      if (q && !r.symbol.toUpperCase().includes(q)) return false;
      return true;
    });
  }, [rows, horizon, outcome, query]);

  return (
    <Card
      title="Graded Predictions Log"
      eyebrow={`${filtered.length} resolved predictions`}
      flush
      actions={
        <div className={gradedLogClasses.toolbar}>
          <Tabs<OutcomeFilter>
            ariaLabel="Outcome filter"
            options={[
              { value: 'all', label: 'All Graded' },
              { value: 'correct', label: 'Correct Only' },
              { value: 'wrong', label: 'Wrong Only' },
            ]}
            value={outcome}
            onChange={setOutcome}
          />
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
      {selected && (
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--border)', fontSize: 13 }}>
          <strong>{selected.symbol}</strong>{' '}
          <span className="muted">
            Predicted {SIGNAL_LABELS[selected.signal ?? ''] ?? selected.signal ?? '—'} ({formatScore(selected.score)})
            {' '}· Actual {formatPctValue(selected.actual_return_pct)}
          </span>
          <div style={{ marginTop: 4 }}>
            {selected.outcome === 'Hit' ? 'Correct — the call matched the realised direction.' : selected.why ?? 'Missed.'}
            {selected.post_signal_shock?.headline ? ` Filing: ${selected.post_signal_shock.headline}` : ''}
          </div>
        </div>
      )}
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
                  <span className={cn('dot', dot)} aria-hidden="true" />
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
                  <span className={cn('dot', r.outcome === 'Hit' ? 'dot-green' : 'dot-red')} aria-hidden="true" />
                  {r.outcome === 'Hit' ? 'Correct' : 'Wrong'}
                </span>
              ) : (
                <span className="muted">No Call</span>
              ),
          },
          {
            key: 'why', label: 'Why',
            render: (r) => {
              if (r.outcome === 'Hit') return <span className="muted">Called correctly.</span>;
              if (!r.outcome) return <span className="muted">No call.</span>;
              const label = REASON_LABELS[r.reason ?? ''] ?? 'Missed';
              return (
                <span className="dot-label" title={r.why ?? undefined}>
                  <span className={cn('dot', reasonDot(r.reason))} aria-hidden="true" />
                  <span>
                    <strong style={{ fontWeight: 500 }}>{label}</strong>
                    {r.why ? <span className="muted"> — {r.why}</span> : null}
                    {r.post_signal_shock?.headline ? (
                      <span className="muted"> · {r.post_signal_shock.headline}</span>
                    ) : null}
                  </span>
                </span>
              );
            },
          },
        ]}
        rows={filtered}
        rowKey={(r) => `${r.decision_date}-${r.horizon}-${r.symbol}`}
        emptyTitle="No graded predictions match"
        emptyDetail="Widen the filters, or wait for the next cohort to resolve."
        onRowClick={(r) => setSelected(r)}
      />
    </Card>
  );
}
