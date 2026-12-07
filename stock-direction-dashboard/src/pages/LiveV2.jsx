/**
 * M7 live v2 shadow page.
 *
 * Everything on this page comes from the frozen champion and the artefacts the
 * daily runner wrote. Nothing here scores, retrains or appends: the banner says
 * so, and the endpoints it reads are read-only by construction.
 *
 * The page is deliberately explicit about what is *not* yet measured. The
 * forward shadow ledger starts empty and stays pending until a decision date's
 * 20-session horizon has actually traded, so the tracker shows the pending count
 * rather than an empty chart that reads like zero.
 */
import { useCallback, useMemo, useState } from 'react';
import { AlertTriangle, RefreshCw, Search } from 'lucide-react';

import { api } from '../lib/api';
import { SIGNAL_META } from '../lib/constants';
import { useResource } from '../hooks/useResource';
import {
  Badge,
  Button,
  Callout,
  Empty,
  ErrorNote,
  KeyValue,
  Loading,
  Mono,
  PageHeader,
  Panel,
  Section,
  SourceTag,
  Stat,
  StatGrid,
  Table,
  Warnings,
} from '../components/ui';

const FILTERS = [
  { value: 'all', label: 'All' },
  { value: 'UP', label: 'UP' },
  { value: 'DOWN', label: 'DOWN' },
  { value: 'FLAT', label: 'FLAT' },
];

function ShadowBanner() {
  return (
    <div className="mb-5 flex items-start gap-3 border-l-[5px] border-[var(--ink)] bg-[var(--surface-sunken)] px-4 py-3">
      <AlertTriangle size={18} className="mt-0.5 shrink-0" />
      <div>
        <p className="text-[.9375rem] font-semibold">PAPER / SHADOW RESEARCH MODE — no orders are sent, no capital is at risk.</p>
        <p className="mt-1 text-[.8125rem] leading-relaxed text-[var(--ink-2)]">
          Every number here is produced by the frozen champion <Mono>m4_mh_ridge_h5_ema5</Mono> on resolved NSE data. The target
          weights are a paper book, not an instruction. The forward ledger below records what the champion decided and reconciles each
          decision only after its 20-session horizon has actually traded.
        </p>
      </div>
    </div>
  );
}

function HealthBadge({ health }) {
  if (!health) return null;
  const tone = health.status === 'OK' ? 'badge-ghost' : health.status === 'WARN' ? 'badge-dashed' : 'badge-alert';
  return <Badge tone={tone}>{health.status ?? 'UNKNOWN'}</Badge>;
}

function bps(value) {
  if (value == null || Number.isNaN(value)) return '—';
  return `${value > 0 ? '+' : ''}${Number(value).toFixed(1)} bps`;
}

function pct(value, digits = 2) {
  if (value == null || Number.isNaN(value)) return '—';
  return `${(value * 100).toFixed(digits)}%`;
}

function PortfolioPanel({ portfolio }) {
  const book = portfolio?.data;
  if (!book) return <Empty title="No target book yet" detail="Run the daily shadow runner to produce one." />;
  const weights = book.weights ?? {};
  const caps = book.caps ?? {};
  const detail = book.member_detail ?? [];
  const sectors = Object.entries(book.sector_totals ?? {}).sort((a, b) => b[1] - a[1]);
  return (
    <Panel
      title="Target book (netted K15)"
      eyebrow="Paper weights"
      info={{
        what: 'The inverse-vol book the frozen champion would hold, capped at 10% per name and 25% per sector.',
        reads:
          'Weights start from the frozen inverse-vol sizer and are then capped by stockml.live.portfolio_live, because the frozen sizer never applies its own sector cap — the uncapped book is reported beside it so the difference is visible.',
        ideal: 'Sector weight under 25% and single-name weight under 10%, both holding at all times.',
      }}
      actions={<Badge tone="badge-ghost">{detail.length || Object.keys(weights).length} names</Badge>}
    >
      <StatGrid columns={4}>
        <Stat label="Decision date" value={book.decision_date ?? '—'} info={{ what: 'The session the score was computed for.' }} />
        <Stat
          label="Max sector weight"
          value={pct(caps.max_sector_weight_realised)}
          info={{
            what: 'The largest single-sector allocation in the capped book.',
            reads: `Cap is ${pct(caps.max_sector_weight)}.`,
            ideal: 'At or below the cap.',
          }}
        />
        <Stat
          label="Uncapped sector max"
          value={pct(book.uncapped_inverse_vol_max_sector_weight)}
          info={{
            what: 'What the frozen inverse-vol sizer would have allocated to its largest sector.',
            reads:
              'The frozen stockml.backtest.v2_backtest.inverse_vol_weights computes a sector cap and never applies it: max_sector of 0.25, 0.15 and 0.10 return identical books. This is the number that defect produces.',
            ideal: 'Equal to the capped figure.',
          }}
        />
        <Stat
          label="Max single name"
          value={pct(caps.max_stock_weight_realised)}
          info={{ what: 'The largest single-name allocation.', reads: `Cap is ${pct(caps.max_stock_weight)}.` }}
        />
      </StatGrid>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Panel title="Sector totals" eyebrow="Capped book" flush>
          <Table
            dense
            rowKey={(row) => row[0]}
            columns={[
              { key: 'sector', label: 'Sector', render: (row) => row[0] },
              { key: 'weight', label: 'Weight', align: 'right', mono: true, render: (row) => pct(row[1]) },
            ]}
            rows={sectors}
            empty="No sectors"
          />
        </Panel>
        <Panel title="Held names" eyebrow="Top 15 by champion score" flush>
          <Table
            dense
            rowKey={(row) => row.symbol}
            columns={[
              { key: 'rank', label: '#', mono: true },
              { key: 'symbol', label: 'Symbol', strong: true },
              { key: 'sector', label: 'Sector' },
              {
                key: 'target_portfolio_weight',
                label: 'Weight',
                align: 'right',
                mono: true,
                render: (row) => pct(row.target_portfolio_weight),
              },
              {
                key: 'drivers',
                label: 'Top driver',
                render: (row) => {
                  const top = (row.drivers ?? [])[0];
                  if (!top) return '—';
                  return (
                    <span title={`contribution ${top.contribution.toFixed(3)}`}>
                      {top.feature} <span className="text-[var(--ink-2)]">{top.direction === 'bullish' ? '↑' : '↓'}</span>
                    </span>
                  );
                },
              },
            ]}
            rows={detail.sort((a, b) => a.rank - b.rank)}
            empty="No held names"
          />
        </Panel>
      </div>
    </Panel>
  );
}

function ShadowPanel({ shadow }) {
  const data = shadow?.data;
  if (!data) return <Empty title="No shadow ledger yet" detail="The first daily run appends it." />;
  const realised = data.realised ?? {};
  const curve = data.paper_equity ?? [];
  const status = data.status ?? 'PENDING';
  return (
    <Panel
      title="Forward shadow ledger"
      eyebrow="Live paper performance"
      info={{
        what: 'What the champion actually decided on resolved live days, reconciled once each 20-session horizon traded.',
        reads:
          'Rank IC and the decile spread are computed only on rows whose full entry-to-exit window has closed. Pending rows are counted, never dropped, so an early ledger cannot look like a measured result.',
        ideal: 'A rolling 20-day IC at or above the +0.015 the sealed holdout bar set, on a growing resolved count.',
      }}
      actions={<Badge tone={status === 'MEASURED' ? 'badge-ghost' : 'badge-dashed'}>{status}</Badge>}
    >
      <StatGrid columns={4}>
        <Stat label="Ledger rows" value={data.ledger_rows ?? 0} info={{ what: 'Appended prediction rows, one per symbol per decision date.' }} />
        <Stat label="Resolved" value={data.resolved_rows ?? 0} info={{ what: 'Rows whose 20-session horizon has fully traded.' }} />
        <Stat label="Pending" value={data.pending_rows ?? 0} info={{ what: 'Rows still inside their horizon; not yet measurable.' }} />
        <Stat
          label="Decision dates"
          value={data.distinct_decision_dates ?? 0}
          info={{ what: 'Distinct sessions with a decision. Append-only, so this only grows.' }}
        />
      </StatGrid>

      {status !== 'MEASURED' ? (
        <Callout tone="quiet" className="mt-4">
          <strong>Tracker starts empty by design.</strong> {data.note ?? 'No decision date yet has a fully traded 20-session horizon.'}{' '}
          The page updates itself as dates resolve — nothing here can be filled in by a forward fill.
          {(realised.dates_below_min_cross_section ?? []).length > 0 && (
            <span className="mt-1 block">
              {(realised.dates_below_min_cross_section ?? []).length} resolved date(s) hold fewer than{' '}
              {realised.min_cross_section ?? 20} names, too thin for a Rank IC to mean anything, so they are reported rather than averaged.
            </span>
          )}
        </Callout>
      ) : (
        <div className="mt-4 grid gap-4 lg:grid-cols-2">
          <StatGrid columns={2}>
            <Stat
              label="Rolling 20d Rank IC"
              value={realised.rolling_20d_rank_ic == null ? '—' : realised.rolling_20d_rank_ic.toFixed(4)}
              info={{ what: 'Mean daily Rank IC over the last 20 resolved dates.', ideal: 'Above 0.' }}
            />
            <Stat
              label="Rolling 60d Rank IC"
              value={realised.rolling_60d_rank_ic == null ? '—' : realised.rolling_60d_rank_ic.toFixed(4)}
              info={{ what: 'Mean daily Rank IC over the last 60 resolved dates.' }}
            />
            <Stat label="Q5−Q1" value={bps(realised.q5_minus_q1_bps_mean)} info={{ what: 'Top decile minus bottom decile realised excess return.' }} />
            <Stat label="Resolved dates" value={realised.n_dates ?? 0} info={{ what: 'Exit dates with a full cross-section of outcomes.' }} />
          </StatGrid>
          <Panel title="Paper equity curve" eyebrow="Netted K15 vs equal-weight NIFTY 200" flush>
            <Table
              dense
              rowKey={(row) => row.decision_date}
              columns={[
                { key: 'decision_date', label: 'Decision', mono: true },
                { key: 'net', label: 'Net 20d', mono: true, render: (row) => pct(row.net) },
                { key: 'cum_net', label: 'Cumulative', mono: true, render: (row) => pct(row.cum_net - 1) },
                { key: 'bench_ew200', label: 'EW 200', mono: true, render: (row) => pct(row.bench_ew200) },
                { key: 'turnover', label: 'Turnover', mono: true, render: (row) => pct(row.turnover) },
              ]}
              rows={[...curve].reverse()}
              empty="No resolved dates yet"
            />
          </Panel>
        </div>
      )}
    </Panel>
  );
}

function HealthPanel({ health }) {
  const data = health?.data;
  if (!data) return <Empty title="No health report yet" detail="Run the daily shadow runner." />;
  const drift = data.feature_drift ?? {};
  const regime = data.market_regime ?? {};
  const fresh = data.data_freshness ?? {};
  const tilt = data.portfolio_tilt ?? {};
  return (
    <Panel
      title="Live health, drift and regime"
      eyebrow="Guardrails"
      info={{
        what: 'Freshness, feature drift, the book\'s factor tilt, and the VIX regime — the checks that decide whether today\'s score is trustworthy.',
        reads:
          'Each feature is gated by the test that fits its shape: PSI against the pooled recent cross-sections for cross-sectional columns, and the cross-sectional mean\'s position in its own daily history for the session-level columns that have no distribution.',
      }}
      actions={<HealthBadge health={data} />}
    >
      {data.blocking ? (
        <Callout tone="alert" className="mb-4">
          <strong>{data.status}</strong> {data.message}
        </Callout>
      ) : null}

      <StatGrid columns={4}>
        <Stat
          label="Latest Bhavcopy"
          value={fresh.latest_bhavcopy_session ?? '—'}
          info={{
            what: 'The most recent Bhavcopy session staged.',
            reads: 'If it is behind the decision date the run stops with AWAITING_BHAVCOPY rather than scoring a stale flow input.',
          }}
        />
        <Stat
          label="Missing tickers"
          value={fresh.missing_ticker_count ?? 0}
          info={{ what: 'Universe names with no row for the decision date.' }}
        />
        <Stat
          label="India VIX"
          value={regime.vix_level == null ? '—' : regime.vix_level.toFixed(2)}
          unit={regime.regime && regime.regime !== 'UNKNOWN' ? regime.regime.toLowerCase() : undefined}
          info={{ what: 'The decision date\'s close, with the 20-day median beside it in the note below.' }}
        />
        <Stat
          label="Book ann. vol"
          value={tilt.annualised_vol_pct == null ? '—' : `${tilt.annualised_vol_pct.toFixed(1)}%`}
          info={{ what: 'Annualised volatility of the target weights from each name\'s 60-day sigma.' }}
        />
      </StatGrid>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Panel title="Drift gates" eyebrow="43 frozen features" flush>
          <Table
            dense
            rowKey={(row) => row.feature}
            columns={[
              { key: 'feature', label: 'Feature' },
              { key: 'psi', label: 'PSI', align: 'right', mono: true, render: (row) => (row.psi == null ? 'n/a' : row.psi.toFixed(3)) },
              {
                key: 'shift',
                label: 'Shift',
                align: 'right',
                mono: true,
                render: (row) => (row.shift == null ? 'n/a' : `${row.shift > 0 ? '+' : ''}${row.shift.toFixed(2)}σ`),
              },
              {
                key: 'gate',
                label: 'Gate',
                render: (row) => <Badge tone={row.over ? 'badge-alert' : 'badge-ghost'}>{row.gate}</Badge>,
              },
            ]}
            rows={(drift.worst_10_psi ?? []).map((row) => ({
              feature: row.feature,
              psi: row.psi,
              gate: 'PSI > 0.20',
              over: row.psi > (drift.psi_warn_threshold ?? 0.2),
            }))}
            empty="No cross-sectional features scored"
          />
          <div className="px-3 py-2 text-[.75rem] text-[var(--ink-2)]">
            Over gate: {(drift.features_above_threshold ?? []).join(', ') || 'none'}
          </div>
        </Panel>
        <div className="grid content-start gap-4">
          <Panel title="Regime" eyebrow="Market context" flush>
            <KeyValue rows={[['India VIX', regime.vix_level == null ? '—' : regime.vix_level.toFixed(2)]]} />
            <KeyValue rows={[['20d median VIX', regime.vix_20d_median == null ? '—' : regime.vix_20d_median.toFixed(2)]]} />
            <KeyValue rows={[['Regime', regime.regime ?? '—']]} />
            <KeyValue rows={[['Portfolio σ60', tilt.portfolio_sigma_60 == null ? '—' : tilt.portfolio_sigma_60.toFixed(5)]]} />
            <KeyValue rows={[['Portfolio Amihud', tilt.portfolio_amihud_20d == null ? '—' : tilt.portfolio_amihud_20d.toExponential(2)]]} />
            <KeyValue rows={[['Sector concentration', pct(tilt.sector_concentration)]]} />
          </Panel>
          <Warnings warnings={data.warnings} />
        </div>
      </div>
    </Panel>
  );
}

function BenchmarksPanel({ benchmarks }) {
  const data = benchmarks?.data;
  if (!data) return <Empty title="No benchmark artefacts" detail="The OOF and holdout reports are not present." />;
  const gates = data.holdout_gates ?? {};
  return (
    <Panel
      title="Benchmarks the shadow is judged against"
      eyebrow="Sealed history"
      info={{
        what: 'The out-of-sample and sealed-holdout numbers a live shadow result has to be compared with, not against the backtest it came from.',
        reads:
          'The sealed holdout was run once over 2025-12-01..2026-12-04 after the champion was frozen. It is history: nothing on this page re-reads or re-grades it.',
      }}
      actions={data.holdout_verdict == null ? null : <Badge tone={data.holdout_verdict ? 'badge-ghost' : 'badge-alert'}>{data.holdout_verdict ? 'PASS' : 'FAIL'}</Badge>}
    >
      <StatGrid columns={4}>
        <Stat label="OOF span" value={(data.oof_span ?? []).join(' → ') || '—'} info={{ what: 'The training-era out-of-sample window.' }} />
        <Stat label="Holdout span" value={(data.holdout_valid_span ?? []).join(' → ') || '—'} info={{ what: 'The sealed holdout evaluation span.' }} />
        <Stat label="Holdout Rank IC" value={data.holdout_ic == null ? '—' : data.holdout_ic.toFixed(4)} info={{ what: 'Daily mean Rank IC over the sealed holdout.' }} />
        <Stat
          label="Holdout gates"
          value={Object.values(gates).filter(Boolean).length + ' / ' + Object.keys(gates).length}
          info={{ what: 'Pre-registered gates cleared by the single sealed run.', reads: 'H3 — active directional precision — is the one that failed.' }}
        />
      </StatGrid>
      <div className="mt-4 flex flex-wrap gap-2">
        {Object.entries(gates).map(([key, value]) => (
          <Badge key={key} tone={value ? 'badge-ghost' : 'badge-alert'}>
            {key} {value ? 'pass' : 'fail'}
          </Badge>
        ))}
      </div>
    </Panel>
  );
}

export default function LiveV2() {
  const [filter, setFilter] = useState('all');
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState(null);

  const latest = useResource((options) => api.liveV2Latest({ limit: 200 }, options), { pollMs: 60000 });
  const portfolio = useResource((options) => api.liveV2Portfolio(options), { pollMs: 60000 });
  const shadow = useResource((options) => api.liveV2Shadow(options), { pollMs: 60000 });
  const health = useResource((options) => api.liveV2Health(options), { pollMs: 60000 });
  const benchmarks = useResource((options) => api.liveV2Benchmarks(options), { pollMs: 60000 });

  const rows = useMemo(() => {
    const all = latest.data?.predictions ?? [];
    const needle = query.trim().toUpperCase();
    return all.filter((row) => {
      if (filter !== 'all' && row.signal !== filter) return false;
      if (needle && !String(row.symbol).toUpperCase().includes(needle)) return false;
      return true;
    });
  }, [latest.data, filter, query]);

  const counts = latest.data?.signal_counts ?? {};
  const refreshAll = useCallback(() => {
    latest.refresh();
    portfolio.refresh();
    shadow.refresh();
    health.refresh();
    benchmarks.refresh();
  }, [latest, portfolio, shadow, health, benchmarks]);

  return (
    <>
      <PageHeader
        eyebrow="Live v2 · shadow mode"
        title="Live shadow / paper trading engine"
        description="The frozen champion scored on every resolved session, a paper target book, and an append-only forward ledger that reconciles each decision only after its 20-session horizon has traded."
        actions={
          <>
            <SourceTag envelope={latest.envelope} />
            <HealthBadge health={health.data} />
            <Button size="sm" variant="quiet" icon={RefreshCw} onClick={refreshAll} title="Re-read every live artifact">
              Refresh
            </Button>
          </>
        }
      />

      <ShadowBanner />

      {latest.error && (
        <div className="mb-5">
          <ErrorNote error={latest.error} label="Live predictions unavailable" onRetry={latest.refresh} />
        </div>
      )}

      <Section
        eyebrow="Today"
        title="Latest scored cross-section"
        note="Ranked by the champion score. A signal is a decile label, not a forecast of return."
      >
        <StatGrid columns={4}>
          <Stat label="Decision date" value={latest.data?.decision_date ?? '—'} info={{ what: 'The session the score was computed for.' }} />
          <Stat label="Eligible symbols" value={latest.data?.eligible_symbols ?? 0} info={{ what: 'Names passing the M1 history and liquidity gates.' }} />
          <Stat
            label="UP / FLAT / DOWN"
            value={`${counts.UP ?? 0} / ${counts.FLAT ?? 0} / ${counts.DOWN ?? 0}`}
            info={{ what: 'Decile labels over the eligible cross-section. UP is the top decile, DOWN the bottom.' }}
          />
          <Stat
            label="Champion"
            value={latest.data?.champion ?? '—'}
            info={{ what: 'The frozen champion in config/champion_v2.yaml, unchanged since M6.6.' }}
          />
        </StatGrid>
      </Section>

      <PortfolioPanel portfolio={portfolio} />

      <ShadowPanel shadow={shadow} />

      <HealthPanel health={health} />

      <BenchmarksPanel benchmarks={benchmarks} />

      <Section
        eyebrow="Full book"
        title="NIFTY 200 scored cross-section"
        note="Sortable by clicking a header; filter by signal or search a symbol."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1 border border-[var(--line)] px-2 py-1">
              <Search size={14} className="text-[var(--ink-2)]" />
              <input
                className="w-40 bg-transparent text-[.8125rem] outline-none"
                placeholder="Symbol"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
            </div>
            <Button size="sm" variant="quiet" onClick={() => setSelected(null)} disabled={!selected}>
              Clear selection
            </Button>
          </div>
        }
      >
        {latest.loading && !latest.data ? (
          <Loading label="Scoring the live cross-section" />
        ) : (
          <Panel
            title="Every eligible name"
            eyebrow={`${rows.length} rows`}
            flush
            actions={
              <div className="flex gap-1">
                {FILTERS.map((option) => (
                  <Button
                    key={option.value}
                    size="sm"
                    variant={filter === option.value ? 'primary' : 'quiet'}
                    onClick={() => setFilter(option.value)}
                  >
                    {option.label}
                  </Button>
                ))}
              </div>
            }
          >
            {selected ? (
              <Callout tone="quiet" className="m-3">
                <div className="flex flex-wrap items-center gap-x-6 gap-y-1">
                  <span className="mono font-semibold">{selected.symbol}</span>
                  <span>rank {selected.rank}</span>
                  <span>percentile {pct(selected.percentile, 1)}</span>
                  <span>score {selected.champion_score?.toFixed(4)}</span>
                  <span>
                    drivers: {(selected.drivers ?? []).map((driver) => `${driver.feature} ${driver.contribution.toFixed(2)}`).join(', ') || '—'}
                  </span>
                </div>
              </Callout>
            ) : null}
            <Table
              dense
              rowKey={(row) => `${row.symbol}-${row.rank}`}
              onRowClick={(row) => setSelected(row)}
              columns={[
                { key: 'rank', label: '#', mono: true, strong: true },
                { key: 'symbol', label: 'Symbol', strong: true },
                { key: 'sector', label: 'Sector' },
                { key: 'champion_score', label: 'Score', align: 'right', mono: true, render: (row) => row.champion_score?.toFixed(4) },
                { key: 'percentile', label: 'Pct', align: 'right', mono: true, render: (row) => pct(row.percentile, 1) },
                {
                  key: 'signal',
                  label: 'Signal',
                  render: (row) => {
                    const meta = SIGNAL_META[row.signal] ?? { tone: 'badge-ghost' };
                    return <Badge tone={meta.tone} title={meta.description}>{meta.label}</Badge>;
                  },
                },
                {
                  key: 'target_portfolio_weight',
                  label: 'Target wt',
                  align: 'right',
                  mono: true,
                  render: (row) => (row.target_portfolio_weight > 0 ? pct(row.target_portfolio_weight) : '—'),
                },
                {
                  key: 'drivers',
                  label: 'Top driver',
                  render: (row) => {
                    const top = (row.drivers ?? [])[0];
                    return top ? `${top.feature} ${top.direction === 'bullish' ? '↑' : '↓'}` : '—';
                  },
                },
              ]}
              rows={rows}
              empty="No eligible names for this filter"
            />
          </Panel>
        )}
      </Section>
    </>
  );
}