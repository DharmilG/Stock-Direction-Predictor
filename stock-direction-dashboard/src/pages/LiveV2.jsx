/**
 * M7 live v2 shadow page.
 *
 * Everything on this page comes from the frozen champion and the artefacts the
 * daily runner wrote. Nothing here scores, retrains or appends: the banner says
 * so, and the endpoints it reads are read-only by construction.
 *
 * The page leads with the 5-day outlook because that is the question an operator
 * opens it with, and keeps the 20-day book and the full screener behind a toggle
 * rather than above the fold. It is deliberately explicit about what is not yet
 * measured: the forward shadow ledger starts empty and stays pending until a
 * decision date's horizon has actually traded, so the tracker shows the pending
 * count rather than an empty chart that reads like zero.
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

const VIEWS = [
  { value: 'summary5d', label: '5-Day Direction Summary' },
  { value: 'portfolio20d', label: '20-Day Top-15 Portfolio' },
  { value: 'screener', label: 'Full NIFTY 200 Screener' },
  { value: 'accuracy', label: 'Live Forward Accuracy Tracker' },
];

const ALIGNMENT_META = {
  ALIGNED_UP: { tone: 'badge-solid', label: '5d+20d UP' },
  ALIGNED_DOWN: { tone: 'badge-solid', label: '5d+20d DOWN' },
  '5D_ONLY_UP': { tone: 'badge-mid', label: '5d only UP' },
  '5D_ONLY_DOWN': { tone: 'badge-mid', label: '5d only DOWN' },
  MIXED: { tone: 'badge-dashed', label: 'mixed' },
};

function ShadowBanner() {
  return (
    <div className="mb-5 flex items-start gap-3 border-l-[5px] border-[var(--ink)] bg-[var(--surface-sunken)] px-4 py-3">
      <AlertTriangle size={18} className="mt-0.5 shrink-0" />
      <div>
        <p className="text-[.9375rem] font-semibold">PAPER / SHADOW RESEARCH MODE — no orders are sent, no capital is at risk.</p>
        <p className="mt-1 text-[.8125rem] leading-relaxed text-[var(--ink-2)]">
          The primary engine is <Mono>Variant B — Champion (Rolling 2yr + Vol-Neutral)</Mono>;
          <Mono> Variant A — Legacy Expanding</Mono> keeps running beside it as a frozen legacy shadow so the
          December forward record continues unbroken. The target weights are a paper book, not an instruction.
          Each ledger records what its engine decided and reconciles each decision only after its horizon has
          actually traded. Flow-tag and Kev catalyst pills are read-only context overlays — they never alter
          a score, a rank or a weight.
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

function inr(value) {
  if (value == null || Number.isNaN(value)) return '—';
  return `₹${Number(value).toLocaleString('en-IN', { maximumFractionDigits: 2 })}`;
}

const FLOW_META = {
  JUSTIFIED_UP: { tone: 'badge-solid', label: 'justified up' },
  JUSTIFIED_DOWN: { tone: 'badge-alert', label: 'justified down' },
  UNJUSTIFIED_SPIKE: { tone: 'badge-dashed', label: 'unjustified spike' },
  UNJUSTIFIED_DIP: { tone: 'badge-mid', label: 'unjustified dip' },
  NEUTRAL: { tone: 'badge-ghost', label: 'neutral flow' },
};

function FlowTagPill({ tag }) {
  const meta = FLOW_META[tag] ?? FLOW_META.NEUTRAL;
  return (
    <Badge
      tone={meta.tone}
      title={`Read-only context overlay (v2.1 flow justification): ${tag}. It does not alter the score, rank or weights.`}
    >
      {meta.label}
    </Badge>
  );
}

function CatalystPill({ ctx }) {
  if (!ctx) {
    return (
      <Badge tone="badge-ghost" title="Read-only context overlay (kev-4b): no catalyst data for this name in the last 5 sessions. Does not alter the score or rank.">
        no catalyst data
      </Badge>
    );
  }
  if (ctx.status === 'KEV_OFFLINE') {
    return (
      <Badge tone="badge-dashed" title={`Read-only context overlay (kev-4b): local model offline${ctx.headline ? ` — latest filing: ${ctx.headline}` : ''}. Does not alter the score or rank.`}>
        Kev offline
      </Badge>
    );
  }
  if (ctx.status === 'NO_RECENT_FILING') {
    return (
      <Badge tone="badge-ghost" title="Read-only context overlay (kev-4b): no filing decided in the last 5 sessions. Does not alter the score or rank.">
        no recent filing
      </Badge>
    );
  }
  const dir = String(ctx.direction ?? 'neutral');
  const arrow = dir.includes('positive') ? '▲' : dir.includes('negative') ? '▼' : '●';
  const label = `${arrow} ${dir.replace(/_/g, ' ')}`;
  const tip = [
    'Read-only context overlay (kev-4b) — does not alter the score or rank.',
    ctx.headline ? `Latest filing: ${ctx.headline}` : '',
    ctx.catalyst_type ? `Type: ${String(ctx.catalyst_type).replace(/_/g, ' ')}` : '',
    ctx.materiality != null ? `Materiality: ${Number(ctx.materiality).toFixed(2)}` : '',
  ].filter(Boolean).join('\n');
  return <Badge tone="badge-mid" title={tip}>{label}</Badge>;
}

function DriverText({ driver }) {
  if (!driver) return '—';
  return (
    <span title={`contribution ${driver.contribution.toFixed(3)} to the score`}>
      {driver.feature}{' '}
      <span className="text-[var(--ink-2)]">{driver.direction === 'bullish' ? '↑' : '↓'}</span>
    </span>
  );
}

// --------------------------------------------------------------------------- #
// the 5-day outlook
// --------------------------------------------------------------------------- //
function OutlookSummary({ summary }) {
  const data = summary?.data;
  if (!data) return <Empty title="No outlook yet" detail="Run the daily shadow runner to produce one." />;
  const counts = data.summary_counts ?? {};
  const regime = data.market_regime ?? {};
  const aligned = data.aligned_high_conviction ?? {};
  const window = data.next_5_sessions_window ?? [];

  return (
    <>
      <Section
        eyebrow="Next 5 trading days"
        title="Market outlook summary"
        note="The 5-session leg of the frozen champion, ranked on its own. Use it to anticipate and monitor — not as a trading instruction."
      >
        <div className="mb-4 flex flex-wrap items-center gap-2">
          <Badge tone="badge-ghost">Decision {data.decision_date ?? '—'}</Badge>
          {window.length === 2 && <Badge tone="badge-ghost">Grades {window[0]} → {window[1]}</Badge>}
          <Badge tone={regime.regime === 'NORMAL' ? 'badge-ghost' : 'badge-alert'}>
            VIX {regime.vix_level == null ? '—' : regime.vix_level.toFixed(1)} · {regime.regime ?? 'UNKNOWN'}
          </Badge>
          {regime.drift_status && regime.drift_status !== 'OK' && (
            <Badge tone="badge-dashed">{regime.drift_status} · {regime.drift_features_over_gate ?? 0} features over drift gate</Badge>
          )}
          {regime.book_annualised_vol_pct != null && (
            <Badge tone="badge-ghost" title={`computed as sqrt(w'Σw) over the trailing 60 sessions (${regime.book_vol_method ?? ''})`}>
              Book vol {regime.book_annualised_vol_pct.toFixed(1)}%
            </Badge>
          )}
        </div>

        <StatGrid columns={4}>
          <Stat label="Decision date" value={data.decision_date ?? '—'} info={{ what: 'The session the score was computed for.' }} />
          <Stat
            label="Expected risers"
            value={counts.RISE ?? 0}
            info={{ what: 'Names in the top decile of the 5-day score.', ideal: 'A decile of the eligible cross-section.' }}
          />
          <Stat
            label="Expected fallers"
            value={counts.FALL ?? 0}
            info={{ what: 'Names in the bottom decile of the 5-day score.' }}
          />
          <Stat
            label="High-conviction aligned"
            value={(counts.ALIGNED_UP ?? 0) + (counts.ALIGNED_DOWN ?? 0)}
            info={{
              what: 'Names where the 5-day call and the 20-day book agree, both in the same decile tail.',
              reads: `${counts.ALIGNED_UP ?? 0} up and ${counts.ALIGNED_DOWN ?? 0} down.`,
            }}
          />
        </StatGrid>
      </Section>

      <div className="grid gap-4 lg:grid-cols-2">
        <Panel
          title="Top likely to rise"
          eyebrow="Next 5 sessions"
          info={{
            what: 'The top of the 5-day ranking, with the drivers that produced each score.',
            reads: 'Ranked by the unsmoothed 5-day leg; the alignment pill says whether the 20-day book agrees.',
          }}
          actions={<Badge tone="badge-solid">{counts.RISE ?? 0} names</Badge>}
        >
          <Table
            dense
            rowKey={(row) => `r-${row.symbol}`}
            columns={[
              { key: 'rank_5d', label: '#', mono: true, strong: true },
              { key: 'symbol', label: 'Symbol', strong: true },
              { key: 'sector', label: 'Sector' },
              { key: 'score_5d', label: 'Score', align: 'right', mono: true, render: (row) => row.score_5d?.toFixed(3) },
              {
                key: 'alignment',
                label: '5d + 20d',
                render: (row) => {
                  const meta = ALIGNMENT_META[row.alignment] ?? { tone: 'badge-ghost', label: row.alignment };
                  return <Badge tone={meta.tone}>{meta.label}</Badge>;
                },
              },
              { key: 'flow_tag', label: 'Flow context', render: (row) => <FlowTagPill tag={row.flow_tag} /> },
              { key: 'catalyst_context', label: 'Recent catalyst (Kev)', render: (row) => <CatalystPill ctx={row.catalyst_context} /> },
              { key: 'top_driver', label: 'Top driver', render: (row) => <DriverText driver={row.top_driver} /> },
            ]}
            rows={(data.top_risers ?? []).slice(0, 15)}
            empty="No risers"
          />
        </Panel>

        <Panel
          title="Top likely to fall"
          eyebrow="Next 5 sessions"
          info={{
            what: 'The bottom of the 5-day ranking.',
            reads: 'A FALL label is the short horizon ranking a name in its bottom decile; it is a monitoring signal, not a short instruction.',
          }}
          actions={<Badge tone="badge-alert">{counts.FALL ?? 0} names</Badge>}
        >
          <Table
            dense
            rowKey={(row) => `f-${row.symbol}`}
            columns={[
              { key: 'rank_5d', label: '#', mono: true, strong: true },
              { key: 'symbol', label: 'Symbol', strong: true },
              { key: 'sector', label: 'Sector' },
              { key: 'score_5d', label: 'Score', align: 'right', mono: true, render: (row) => row.score_5d?.toFixed(3) },
              {
                key: 'alignment',
                label: '5d + 20d',
                render: (row) => {
                  const meta = ALIGNMENT_META[row.alignment] ?? { tone: 'badge-ghost', label: row.alignment };
                  return <Badge tone={meta.tone}>{meta.label}</Badge>;
                },
              },
              { key: 'flow_tag', label: 'Flow context', render: (row) => <FlowTagPill tag={row.flow_tag} /> },
              { key: 'catalyst_context', label: 'Recent catalyst (Kev)', render: (row) => <CatalystPill ctx={row.catalyst_context} /> },
              { key: 'top_driver', label: 'Top driver', render: (row) => <DriverText driver={row.top_driver} /> },
            ]}
            rows={(data.top_fallers ?? []).slice(0, 15)}
            empty="No fallers"
          />
        </Panel>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Panel title="High conviction — both horizons up" eyebrow="5d + 20d aligned" flush>
          <Table
            dense
            rowKey={(row) => `au-${row.symbol}`}
            columns={[
              { key: 'rank_5d', label: '5d #', mono: true },
              { key: 'symbol', label: 'Symbol', strong: true },
              { key: 'sector', label: 'Sector' },
              { key: 'score_5d', label: 'Score', align: 'right', mono: true, render: (row) => row.score_5d?.toFixed(3) },
              { key: 'rank_20d', label: '20d #', mono: true },
              { key: 'last_close', label: 'Close', align: 'right', mono: true, render: (row) => inr(row.last_close) },
            ]}
            rows={(aligned.ALIGNED_UP ?? []).slice(0, 15)}
            empty="Nothing aligned up"
          />
        </Panel>
        <Panel title="High conviction — both horizons down" eyebrow="5d + 20d aligned" flush>
          <Table
            dense
            rowKey={(row) => `ad-${row.symbol}`}
            columns={[
              { key: 'rank_5d', label: '5d #', mono: true },
              { key: 'symbol', label: 'Symbol', strong: true },
              { key: 'sector', label: 'Sector' },
              { key: 'score_5d', label: 'Score', align: 'right', mono: true, render: (row) => row.score_5d?.toFixed(3) },
              { key: 'rank_20d', label: '20d #', mono: true },
              { key: 'last_close', label: 'Close', align: 'right', mono: true, render: (row) => inr(row.last_close) },
            ]}
            rows={(aligned.ALIGNED_DOWN ?? []).slice(0, 15)}
            empty="Nothing aligned down"
          />
        </Panel>
      </div>

      <Callout tone="quiet" className="mt-4">
        <strong>How to read the two horizons.</strong> {data.interpretation}
      </Callout>
    </>
  );
}

// --------------------------------------------------------------------------- #
// 20-day book
// --------------------------------------------------------------------------- //
function PortfolioPanel({ portfolio }) {
  const book = portfolio?.data;
  if (!book) return <Empty title="No target book yet" detail="Run the daily shadow runner to produce one." />;
  const caps = book.caps ?? {};
  const detail = book.member_detail ?? [];
  const sectors = Object.entries(book.sector_totals ?? {}).sort((a, b) => b[1] - a[1]);
  return (
    <Panel
      title="Target book (netted K15)"
      eyebrow="20-day portfolio · paper weights"
      info={{
        what: 'The inverse-vol book the frozen champion would hold, capped at 10% per name and 25% per sector.',
        reads:
          'Weights start from the frozen inverse-vol sizer and are then capped by stockml.live.portfolio_live, because the frozen sizer never applies its own sector cap — the uncapped book is reported beside it so the difference is visible.',
        ideal: 'Sector weight under 25% and single-name weight under 10%, both holding at all times.',
      }}
      actions={<Badge tone="badge-ghost">{detail.length} names</Badge>}
    >
      <StatGrid columns={4}>
        <Stat label="Max sector weight" value={pct(caps.max_sector_weight_realised)} info={{ what: 'The largest single-sector allocation in the capped book.', reads: `Cap is ${pct(caps.max_sector_weight)}.` }} />
        <Stat label="Uncapped sector max" value={pct(book.uncapped_inverse_vol_max_sector_weight)} info={{ what: 'What the frozen inverse-vol sizer would have allocated to its largest sector.', reads: 'The frozen sizer computes a sector cap and never applies it: max_sector of 0.25, 0.15 and 0.10 return identical books.' }} />
        <Stat label="Max single name" value={pct(caps.max_stock_weight_realised)} info={{ what: 'The largest single-name allocation.', reads: `Cap is ${pct(caps.max_stock_weight)}.` }} />
        <Stat label="Held names" value={detail.length} info={{ what: 'The top 15 by champion score.' }} />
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
              { key: 'target_portfolio_weight', label: 'Weight', align: 'right', mono: true, render: (row) => pct(row.target_portfolio_weight) },
              { key: 'flow_tag', label: 'Flow context', render: (row) => <FlowTagPill tag={row.flow_tag} /> },
              { key: 'catalyst_context', label: 'Recent catalyst (Kev)', render: (row) => <CatalystPill ctx={row.catalyst_context} /> },
              { key: 'drivers', label: 'Top driver', render: (row) => <DriverText driver={(row.drivers ?? [])[0]} /> },
            ]}
            rows={[...detail].sort((a, b) => a.rank - b.rank)}
            empty="No held names"
          />
        </Panel>
      </div>
    </Panel>
  );
}

// --------------------------------------------------------------------------- #
// Variant B shadow challenger (v2.3 Part 1) - separate files, never Variant A
// --------------------------------------------------------------------------- //
function ChallengerPanel({ challenger }) {
  const data = challenger?.data;
  if (!data) {
    return (
      <Panel title="Variant B shadow challenger" eyebrow="v2.2b - rolling 2.0yr + sigma60-orthogonalised">
        <Empty
          title="No Variant B run yet"
          detail="Run the daily runner — Variant B is the primary engine since M8 and runs by default. Variant A artefacts are unaffected either way."
        />
      </Panel>
    );
  }
  const cmp = data.comparison_vs_a ?? {};
  const top = (data.top15 ?? []).slice(0, 15);
  return (
    <Panel
      title="Variant B shadow challenger"
      eyebrow="v2.2b - rolling 2.0yr + sigma60-orthogonalised + EMA5"
      info={{
        what: 'The v2.2 Variant B book scored on the same live cross-section as the frozen champion.',
        reads: 'Written only by the opt-in --challenger-b run into its own ledger; nothing here can alter the Variant A book or its grading.',
      }}
      actions={<Badge tone="badge-dashed">CHALLENGER - {data.ledger_b_rows ?? 0} ledger rows</Badge>}
    >
      <StatGrid columns={4}>
        <Stat label="Decision date" value={data.decision_date ?? '—'} />
        <Stat label="Eligible" value={data.eligible ?? 0} />
        <Stat label="Top-15 overlap with A" value={`${cmp.overlap_count ?? 0} / 15`} info={{ what: 'Names held by both books today.' }} />
        <Stat label="B-only names" value={(cmp.b_only ?? []).join(', ') || '—'} info={{ what: 'In the challenger book but not in Variant A.' }} />
      </StatGrid>
      <div className="mt-4">
        <Table
          dense
          rowKey={(row) => row.symbol}
          columns={[
            { key: 'rank_b', label: 'B #', mono: true, strong: true },
            { key: 'symbol', label: 'Symbol', strong: true },
            { key: 'sector', label: 'Sector' },
            { key: 'score_b', label: 'B score', align: 'right', mono: true, render: (row) => row.score_b?.toFixed(4) },
            { key: 'target_weight_b', label: 'Weight', align: 'right', mono: true, render: (row) => pct(row.target_weight_b) },
          ]}
          rows={top}
          empty="No challenger book yet"
        />
      </div>
    </Panel>
  );
}

// shadow ledger and accuracy
// --------------------------------------------------------------------------- //
function DualAccuracy({ shadowA, shadowB, summaryA, summaryB }) {
  const blocks = [
    { label: 'Variant B — Champion (primary)', shadow: shadowB, summary: summaryB },
    { label: 'Variant A — Legacy Expanding (frozen shadow)', shadow: shadowA, summary: summaryA },
  ];
  return (
    <div className="mb-4 grid gap-4 lg:grid-cols-2">
      {blocks.map(({ label, shadow, summary }) => {
        const m = shadow?.data;
        const acc = summary?.data?.shadow_5d_accuracy ?? {};
        return (
          <Panel key={label} title={label} eyebrow="Live forward shadow accuracy" flush>
            {m ? (
              <StatGrid columns={3}>
                <Stat label="5d resolved / pending" value={`${m.resolved_rows_h5 ?? 0} / ${m.pending_rows_h5 ?? 0}`} info={{ what: 'Rows whose 5-session horizon has fully traded vs still pending.' }} />
                <Stat label="5d hit rate" value={acc.status === 'MEASURED' && acc.directional_hit_rate != null ? acc.directional_hit_rate.toFixed(2) : '—'} info={{ what: 'Share of RISE/FALL calls matching the realised direction on resolved rows.' }} />
                <Stat label="5d Rank IC" value={acc.rank_ic_mean == null ? '—' : acc.rank_ic_mean.toFixed(4)} info={{ what: 'Mean daily Rank IC of the 5-day score on resolved exit dates.' }} />
                <Stat label="20d resolved / pending" value={`${m.resolved_rows ?? 0} / ${m.pending_rows ?? 0}`} info={{ what: 'Rows whose 20-session horizon has fully traded vs still pending.' }} />
                <Stat label="20d rolling IC" value={m.realised?.rolling_20d_rank_ic == null ? '—' : m.realised.rolling_20d_rank_ic.toFixed(4)} info={{ what: 'Mean daily Rank IC over the last 20 resolved 20d exit dates.' }} />
                <Stat label="Decision dates" value={m.distinct_decision_dates ?? 0} info={{ what: 'Distinct decision dates in this engine\u2019s forward ledger.' }} />
              </StatGrid>
            ) : (
              <div className="px-3 py-2 text-[.8125rem] text-[var(--ink-2)]">No shadow metrics yet for this engine.</div>
            )}
          </Panel>
        );
      })}
    </div>
  );
}

function AccuracyPanel({ shadow, summary }) {
  const metrics = shadow?.data;
  const acc = summary?.data?.shadow_5d_accuracy ?? {};
  const realised20 = metrics?.realised ?? {};
  if (!metrics) return <Empty title="No shadow ledger yet" detail="The first daily run appends it." />;

  return (
    <Panel
      title="Live forward accuracy tracker"
      eyebrow="Shadow ledger · both horizons"
      info={{
        what: 'What the champion actually decided on resolved live days, reconciled once each horizon closed.',
        reads:
          'The 5-day block grades six sessions after its decision date, so it fills in first; the 20-day block is the portfolio-grade measure. Rows inside an unclosed horizon are counted as pending, never dropped.',
        ideal: 'A rolling 20-day Rank IC at or above the +0.015 the sealed holdout bar set, on a growing resolved count.',
      }}
      actions={<Badge tone={metrics.status === 'MEASURED' ? 'badge-ghost' : 'badge-dashed'}>{metrics.status}</Badge>}
    >
      <StatGrid columns={4}>
        <Stat label="5-day resolved" value={metrics.resolved_rows_h5 ?? 0} info={{ what: 'Rows whose 5-session horizon has fully traded.' }} />
        <Stat label="5-day pending" value={metrics.pending_rows_h5 ?? 0} info={{ what: 'Rows still inside their 5-session horizon.' }} />
        <Stat label="20-day resolved" value={metrics.resolved_rows ?? 0} info={{ what: 'Rows whose 20-session horizon has fully traded.' }} />
        <Stat label="20-day pending" value={metrics.pending_rows ?? 0} info={{ what: 'Rows still inside their 20-session horizon.' }} />
      </StatGrid>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Panel title="5-day directional call" eyebrow="Realised" flush>
          {acc.status === 'MEASURED' ? (
            <>
              <StatGrid columns={2}>
                <Stat label="Directional hit rate" value={acc.directional_hit_rate == null ? '—' : pct(acc.directional_hit_rate)} info={{ what: 'How often a RISE or FALL call matched the realised direction.' }} />
                <Stat label="Rank IC" value={acc.rank_ic_mean == null ? '—' : acc.rank_ic_mean.toFixed(4)} info={{ what: 'Daily mean Rank IC of the 5-day score against the realised excess return.' }} />
                <Stat label="Rolling 20d IC" value={acc.rolling_20d_rank_ic == null ? '—' : acc.rolling_20d_rank_ic.toFixed(4)} info={{ what: 'Mean Rank IC over the last 20 resolved dates.' }} />
                <Stat label="Resolved dates" value={acc.n_dates ?? 0} info={{ what: 'Exit dates with a full cross-section of outcomes.' }} />
              </StatGrid>
              <div className="mt-3 px-3 text-[.8125rem] text-[var(--ink-2)]">
                {Object.entries(acc.rise_fall_counts ?? {}).map(([k, v]) => `${k}: ${v}`).join(' · ')}
              </div>
            </>
          ) : (
            <Callout tone="quiet" className="m-3">
              <strong>Pending.</strong> {acc.note} The tracker fills itself as dates resolve — nothing here can be filled in by a forward fill.
            </Callout>
          )}
        </Panel>
        <Panel title="20-day portfolio call" eyebrow="Realised" flush>
          {metrics.status === 'MEASURED' ? (
            <StatGrid columns={2}>
              <Stat label="Rolling 20d IC" value={realised20.rolling_20d_rank_ic == null ? '—' : realised20.rolling_20d_rank_ic.toFixed(4)} info={{ what: 'Mean daily Rank IC over the last 20 resolved exit dates.' }} />
              <Stat label="Rolling 60d IC" value={realised20.rolling_60d_rank_ic == null ? '—' : realised20.rolling_60d_rank_ic.toFixed(4)} info={{ what: 'Mean over the last 60 resolved exit dates.' }} />
              <Stat label="Q5−Q1" value={bps(realised20.q5_minus_q1_bps_mean)} info={{ what: 'Top decile minus bottom decile realised excess return.' }} />
              <Stat label="Resolved dates" value={realised20.n_dates ?? 0} info={{ what: `Exit dates with at least ${realised20.min_cross_section ?? 20} resolved names.` }} />
            </StatGrid>
          ) : (
            <Callout tone="quiet" className="m-3">
              <strong>Pending.</strong> {metrics.note ?? 'No 20-session horizon has closed yet.'}
            </Callout>
          )}
        </Panel>
      </div>

      <Panel title="Paper equity curve" eyebrow="Netted K15 vs equal-weight NIFTY 200" flush className="mt-4">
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
          rows={[...(metrics.paper_equity ?? [])].reverse()}
          empty="No resolved dates yet"
        />
      </Panel>
    </Panel>
  );
}

// --------------------------------------------------------------------------- #
// health
// --------------------------------------------------------------------------- //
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
        what: "Freshness, feature drift, the book's factor tilt, and the VIX regime — the checks that decide whether today's score is trustworthy.",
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
        <Stat label="Latest Bhavcopy" value={fresh.latest_bhavcopy_session ?? '—'} info={{ what: 'The most recent Bhavcopy session staged.', reads: 'If it is behind the decision date the run stops with AWAITING_BHAVCOPY rather than scoring a stale flow input.' }} />
        <Stat label="Missing tickers" value={fresh.missing_ticker_count ?? 0} info={{ what: 'Universe names with no row for the decision date.' }} />
        <Stat label="India VIX" value={regime.vix_level == null ? '—' : regime.vix_level.toFixed(2)} unit={regime.regime && regime.regime !== 'UNKNOWN' ? regime.regime.toLowerCase() : undefined} info={{ what: "The decision date's close." }} />
        <Stat
          label="Book ann. vol"
          value={tilt.annualised_vol_pct == null ? '—' : `${tilt.annualised_vol_pct.toFixed(1)}%`}
          info={{
            what: "The book's annualised volatility as sqrt(w'Σw) over trailing 60-session returns.",
            reads: tilt.vol_note ?? `The independent-variance figure beside it was ${tilt.annualled_placeholder ?? ''}`,
          }}
        />
      </StatGrid>
      {tilt.portfolio_sigma_60_independent != null && (
        <div className="mt-3 px-1 text-[.8125rem] text-[var(--ink-2)]">
          True covariance vol {pct(tilt.annualised_vol_pct)} vs the independent-variance figure {pct(tilt.annualised_vol_pct_independent)} —
          correlation multiplies the book's real risk by about {tilt.correlation_uplift?.toFixed(2)}x over the naive sum, because these
          names move together ({tilt.covariance_window_sessions} sessions × {tilt.covariance_names} names).
        </div>
      )}
      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Panel title="Drift gates" eyebrow="43 frozen features" flush>
          <Table
            dense
            rowKey={(row) => row.feature}
            columns={[
              { key: 'feature', label: 'Feature' },
              { key: 'psi', label: 'PSI', align: 'right', mono: true, render: (row) => (row.psi == null ? 'n/a' : row.psi.toFixed(3)) },
              { key: 'shift', label: 'Shift', align: 'right', mono: true, render: (row) => (row.shift == null ? 'n/a' : `${row.shift > 0 ? '+' : ''}${row.shift.toFixed(2)}σ`) },
              { key: 'gate', label: 'Gate', render: (row) => <Badge tone={row.over ? 'badge-alert' : 'badge-ghost'}>{row.gate}</Badge> },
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

// --------------------------------------------------------------------------- //
// benchmarks
// --------------------------------------------------------------------------- //
function BenchmarksPanel({ benchmarks }) {
  const data = benchmarks?.data;
  if (!data) return <Empty title="No benchmark artefacts" detail="The OOF and holdout reports are not present." />;
  const gates = data.holdout_gates ?? {};
  return (
    <Panel
      title="Benchmarks the shadow is judged against"
      eyebrow="Sealed history"
      info={{
        what: 'The out-of-sample and sealed-holdout numbers a live shadow result has to be compared with.',
        reads: 'The sealed holdout was run once over 2025-12-01..2026-12-04 after the champion was frozen. It is history: nothing on this page re-reads or re-grades it.',
      }}
      actions={data.holdout_verdict == null ? null : <Badge tone={data.holdout_verdict ? 'badge-ghost' : 'badge-alert'}>{data.holdout_verdict ? 'PASS' : 'FAIL'}</Badge>}
    >
      <StatGrid columns={4}>
        <Stat label="OOF span" value={(data.oof_span ?? []).join(' → ') || '—'} info={{ what: 'The training-era out-of-sample window.' }} />
        <Stat label="Holdout span" value={(data.holdout_valid_span ?? []).join(' → ') || '—'} info={{ what: 'The sealed holdout evaluation span.' }} />
        <Stat label="Holdout Rank IC" value={data.holdout_ic == null ? '—' : data.holdout_ic.toFixed(4)} info={{ what: 'Daily mean Rank IC over the sealed holdout.' }} />
        <Stat label="Holdout gates" value={Object.values(gates).filter(Boolean).length + ' / ' + Object.keys(gates).length} info={{ what: 'Pre-registered gates cleared by the single sealed run.', reads: 'H3 — active directional precision — is the one that failed.' }} />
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

const VARIANTS = [
  { value: 'b', label: 'Variant B — Champion (Rolling 2yr + Vol-Neutral)' },
  { value: 'a', label: 'Variant A — Legacy Expanding' },
];

export default function LiveV2() {
  const [view, setView] = useState('summary5d');
  const [variant, setVariant] = useState('b');
  const [filter, setFilter] = useState('all');
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState(null);

  const latest = useResource((options) => api.liveV2Latest({ limit: 200, variant }, options), { pollMs: 60000 });
  const summary = useResource((options) => api.liveV2Summary5d(variant, options), { pollMs: 60000 });
  const summaryA = useResource((options) => api.liveV2Summary5d('a', options), { pollMs: 60000 });
  const summaryB = useResource((options) => api.liveV2Summary5d('b', options), { pollMs: 60000 });
  const portfolio = useResource((options) => api.liveV2Portfolio(variant, options), { pollMs: 60000 });
  const shadow = useResource((options) => api.liveV2Shadow(variant, options), { pollMs: 60000 });
  const shadowA = useResource((options) => api.liveV2Shadow('a', options), { pollMs: 60000 });
  const shadowB = useResource((options) => api.liveV2Shadow('b', options), { pollMs: 60000 });
  const health = useResource((options) => api.liveV2Health(options), { pollMs: 60000 });
  const benchmarks = useResource((options) => api.liveV2Benchmarks(options), { pollMs: 60000 });
  const challenger = useResource((options) => api.liveV2Challenger(options), { pollMs: 60000 });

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
    summary.refresh();
    summaryA.refresh();
    summaryB.refresh();
    portfolio.refresh();
    shadow.refresh();
    shadowA.refresh();
    shadowB.refresh();
    health.refresh();
    benchmarks.refresh();
    challenger.refresh();
  }, [latest, summary, summaryA, summaryB, portfolio, shadow, shadowA, shadowB, health, benchmarks, challenger]);

  return (
    <>
      <PageHeader
        eyebrow="Live v2 · shadow mode"
        title="Live shadow / paper trading engine"
        description="The frozen champion scored on every resolved session, a paper target book, and an append-only forward ledger that reconciles each decision only after its horizon has traded."
        actions={
          <>
            <SourceTag envelope={summary.envelope ?? latest.envelope} />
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

      <div className="mb-3 flex flex-wrap items-center gap-2" role="group" aria-label="Live engine">
        {VARIANTS.map((option) => (
          <Button
            key={option.value}
            size="sm"
            variant={variant === option.value ? 'primary' : 'quiet'}
            onClick={() => { setVariant(option.value); setSelected(null); }}
            title={option.label}
          >
            {option.label}
          </Button>
        ))}
        <span className="text-[.75rem] text-[var(--ink-2)]">
          B is the M8 primary engine; A is the frozen legacy shadow. Both ledgers keep updating.
        </span>
      </div>

      <div className="mb-5 flex flex-wrap items-center gap-2">
        {VIEWS.map((option) => (
          <Button
            key={option.value}
            size="sm"
            variant={view === option.value ? 'primary' : 'quiet'}
            onClick={() => setView(option.value)}
            title={option.label}
          >
            {option.label}
          </Button>
        ))}
      </div>

      {view === 'summary5d' && (
        <>
          {summary.loading && !summary.data ? <Loading label="Building the 5-day outlook" /> : <OutlookSummary summary={summary} />}
          {summary.error && <ErrorNote error={summary.error} label="5-day summary unavailable" onRetry={summary.refresh} />}
        </>
      )}

      {view === 'portfolio20d' && (
        <>
          <PortfolioPanel portfolio={portfolio} />
          <BenchmarksPanel benchmarks={benchmarks} />
        </>
      )}

      {view === 'accuracy' && (
        <>
          <DualAccuracy shadowA={shadowA} shadowB={shadowB} summaryA={summaryA} summaryB={summaryB} />
          <ChallengerPanel challenger={challenger} />
          <AccuracyPanel shadow={shadow} summary={summary} />
          <HealthPanel health={health} />
        </>
      )}

      {view === 'screener' && (
        <Section
          eyebrow="Full book"
          title="NIFTY 200 scored cross-section"
          note="Sorted by the 20-day champion rank. Filter by the 20-day signal or search a symbol; click a row for its drivers."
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
          <StatGrid columns={4}>
            <Stat label="Decision date" value={latest.data?.decision_date ?? '—'} info={{ what: 'The session the score was computed for.' }} />
            <Stat label="Eligible symbols" value={counts.eligible ?? counts.eligible === 0 ? counts.eligible : (latest.data?.eligible_symbols ?? 0)} info={{ what: 'Names passing the M1 history and liquidity gates.' }} />
            <Stat label="UP / FLAT / DOWN" value={`${counts.UP ?? 0} / ${counts.FLAT ?? 0} / ${counts.DOWN ?? 0}`} info={{ what: 'Decile labels over the eligible cross-section. UP is the top decile, DOWN the bottom.' }} />
            <Stat label="Champion" value={latest.data?.champion ?? '—'} info={{ what: 'The frozen champion in config/champion_v2.yaml, unchanged since M6.6.' }} />
          </StatGrid>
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
                    <Button key={option.value} size="sm" variant={filter === option.value ? 'primary' : 'quiet'} onClick={() => setFilter(option.value)}>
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
                    <span>20d rank {selected.rank} · score {selected.champion_score?.toFixed(4)}</span>
                    <span>5d rank {selected.rank_5d} · score {selected.score_5d?.toFixed(4)}</span>
                    <span>{selected.alignment}</span>
                    <span className="text-[var(--ink-2)]">
                      5d drivers: {(selected.h5_top_drivers ?? []).map((d) => `${d.feature} ${d.contribution.toFixed(2)}`).join(', ') || '—'}
                    </span>
                  </div>
                </Callout>
              ) : null}
              <Table
                dense
                rowKey={(row) => `${row.symbol}-${row.rank}`}
                onRowClick={(row) => setSelected(row)}
                columns={[
                  { key: 'rank', label: '20d #', mono: true, strong: true },
                  { key: 'symbol', label: 'Symbol', strong: true },
                  { key: 'sector', label: 'Sector' },
                  { key: 'champion_score', label: '20d score', align: 'right', mono: true, render: (row) => row.champion_score?.toFixed(4) },
                  { key: 'rank_5d', label: '5d #', mono: true },
                  { key: 'score_5d', label: '5d score', align: 'right', mono: true, render: (row) => row.score_5d?.toFixed(3) },
                  {
                    key: 'signal',
                    label: '20d signal',
                    render: (row) => {
                      const meta = SIGNAL_META[row.signal] ?? { tone: 'badge-ghost' };
                      return <Badge tone={meta.tone} title={meta.description}>{meta.label}</Badge>;
                    },
                  },
                  {
                    key: 'signal_5d',
                    label: '5d signal',
                    render: (row) => {
                      const tone = row.signal_5d === 'RISE' ? 'badge-solid' : row.signal_5d === 'FALL' ? 'badge-alert' : 'badge-dashed';
                      return <Badge tone={tone}>{row.signal_5d}</Badge>;
                    },
                  },
                  {
                    key: 'alignment',
                    label: '5d + 20d',
                    render: (row) => {
                      const meta = ALIGNMENT_META[row.alignment] ?? { tone: 'badge-ghost', label: row.alignment };
                      return <Badge tone={meta.tone}>{meta.label}</Badge>;
                    },
                  },
                  { key: 'target_portfolio_weight', label: 'Target wt', align: 'right', mono: true, render: (row) => (row.target_portfolio_weight > 0 ? pct(row.target_portfolio_weight) : '—') },
                  { key: 'drivers', label: 'Top 20d driver', render: (row) => <DriverText driver={(row.drivers ?? [])[0]} /> },
                ]}
                rows={rows}
                empty="No eligible names for this filter"
              />
            </Panel>
          )}
        </Section>
      )}
    </>
  );
}