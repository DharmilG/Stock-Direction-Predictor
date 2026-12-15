import { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from '../../../shared/api/client';
import { Button } from '../../../shared/components/Button/Button';
import { Card } from '../../../shared/components/Card/Card';
import { EmptyState } from '../../../shared/components/EmptyState/EmptyState';
import { Skeleton } from '../../../shared/components/Skeleton/Skeleton';
import { Tabs } from '../../../shared/components/Tabs/Tabs';
import { useLivePredictions } from '../../../shared/hooks/useLivePredictions';
import type { StockHistoryRow, SummaryRow } from '../../../shared/types/domain';
import { formatScore, scoreClass } from '../../../shared/utils/format';
import { StockDetailDrawer } from '../../portfolio/StockDetailDrawer/StockDetailDrawer';
import type { DrawerSubject } from '../../portfolio/StockDetailDrawer/stockDetailDrawer.types';
import { OutlookKpiRow } from '../OutlookKpiRow/OutlookKpiRow';
import { PredictionGuide } from '../PredictionGuide/PredictionGuide';
import { computeVerdict } from '../SetupVerdict';
import type { VerdictTone } from '../SetupVerdict/setupVerdict.types';
import { SignalTableCard } from '../SignalTableCard/SignalTableCard';
import type { PredictionsPageProps } from './predictionsPage.types';
import { predictionsPageClasses } from './predictionsPage.styles';

type OutlookTab = 'aligned' | 'risers' | 'fallers';

function toSubject(row: SummaryRow, side: 'rise' | 'fall'): DrawerSubject {
  const verdict = computeVerdict({
    alignment: row.alignment,
    flowTag: row.flow_tag,
    catalystDirection: row.catalyst_context?.direction ?? null,
    side,
  });
  return {
    symbol: row.symbol,
    sector: row.sector,
    lastClose: row.last_close,
    score5d: row.score_5d,
    score20d: row.champion_score ?? null,
    rank5d: row.rank_5d,
    rank20d: row.rank_20d,
    signal5d: row.signal_5d,
    weight: row.target_portfolio_weight ?? null,
    drivers: row.top_drivers ?? row.h5_top_drivers ?? (row.top_driver ? [row.top_driver] : []),
    flowTag: row.flow_tag,
    catalyst: row.catalyst_context ?? null,
    verdictLabel: verdict.label,
  };
}

const VERDICT_RANK: Record<string, number> = {
  'Clean Bullish': 0,
  'Oversold · Check Risk': 1,
  'Stretched · Watch': 1,
  'Short-Term Bounce': 2,
  'Strong Avoid': 0,
  'Bearish Aligned': 1,
  'Short-Term Pullback': 2,
};

function rankedByVerdict(rows: SummaryRow[], side: 'rise' | 'fall'): SummaryRow[] {
  return [...rows].sort((a, b) => {
    const va = computeVerdict({ alignment: a.alignment, flowTag: a.flow_tag, catalystDirection: a.catalyst_context?.direction ?? null, side });
    const vb = computeVerdict({ alignment: b.alignment, flowTag: b.flow_tag, catalystDirection: b.catalyst_context?.direction ?? null, side });
    const ra = VERDICT_RANK[va.label] ?? 3;
    const rb = VERDICT_RANK[vb.label] ?? 3;
    if (ra !== rb) return ra - rb;
    return side === 'rise'
      ? (b.score_5d ?? -99) - (a.score_5d ?? -99)
      : (a.score_5d ?? 99) - (b.score_5d ?? 99);
  });
}

function ExecCard({
  title,
  rows,
  side,
  onSelect,
}: {
  title: string;
  rows: SummaryRow[];
  side: 'rise' | 'fall';
  onSelect: (row: SummaryRow) => void;
}) {
  const toneDot = (tone: VerdictTone) =>
    tone === 'green' ? 'dot-green' : tone === 'red' ? 'dot-red' : tone === 'amber' ? 'dot-amber' : '';
  return (
    <Card title={title} eyebrow={side === 'rise' ? 'Highest-signal risers' : 'Highest-signal avoids'}>
      {rows.length ? (
        <div>
          {rows.map((r) => {
            const v = computeVerdict({
              alignment: r.alignment,
              flowTag: r.flow_tag,
              catalystDirection: r.catalyst_context?.direction ?? null,
              side,
            });
            return (
              <div key={r.symbol} className="exec-row">
                <button
                  type="button"
                  className="symbol-link"
                  aria-label={`Open ${r.symbol} detail`}
                  onClick={() => onSelect(r)}
                >
                  {r.symbol}
                </button>
                <span className={`num ${scoreClass(r.score_5d)}`}>{formatScore(r.score_5d)}</span>
                <span style={{ marginLeft: 'auto' }} className="dot-label">
                  <span className={`dot ${toneDot(v.tone)}`} aria-hidden="true" />
                  {v.label}
                </span>
              </div>
            );
          })}
        </div>
      ) : (
        <EmptyState title="None right now" detail="No names carry this setup today." />
      )}
    </Card>
  );
}

export function PredictionsPage({ onDecisionDate, onStatusMeta }: PredictionsPageProps) {
  const { summary, refresh } = useLivePredictions('b');
  const [tab, setTab] = useState<OutlookTab>('aligned');
  const [subject, setSubject] = useState<DrawerSubject | null>(null);
  const [history, setHistory] = useState<StockHistoryRow[]>([]);

  const data = summary.data;

  useEffect(() => {
    onDecisionDate?.(data?.decision_date ?? null);
    const regime = data?.market_regime;
    onStatusMeta?.({
      vixLabel: regime?.vix_level != null ? `VIX ${regime.vix_level.toFixed(1)}` : null,
      bookVolLabel: null,
    });
  }, [data, onDecisionDate, onStatusMeta]);

  const openRow = useCallback((row: SummaryRow, side: 'rise' | 'fall') => {
    setSubject(toSubject(row, side));
    setHistory([]);
    api
      .stock(row.symbol)
      .then((stock) => {
        if (stock) setHistory(stock.shadow_history ?? []);
      })
      .catch(() => undefined);
  }, []);

  const alignedRows = useMemo(() => {
    const aligned = data?.aligned_high_conviction;
    if (!aligned) return [];
    return [...aligned.ALIGNED_UP, ...aligned.ALIGNED_DOWN];
  }, [data]);

  const activeRows = useMemo(() => {
    if (!data) return [] as SummaryRow[];
    if (tab === 'risers') return data.top_risers ?? [];
    if (tab === 'fallers') return data.top_fallers ?? [];
    return alignedRows;
  }, [data, tab, alignedRows]);

  const activeSide: 'rise' | 'fall' = tab === 'fallers' ? 'fall' : 'rise';

  if (summary.loading && !data) {
    return <Skeleton rows={10} height={22} label="Loading predictions" />;
  }
  if (summary.error) {
    return (
      <div className="error-state" role="alert">
        <strong>Predictions unavailable.</strong>
        <span>{summary.error.message}</span>
        <Button size="sm" onClick={refresh}>Retry</Button>
      </div>
    );
  }
  if (!data) {
    return (
      <EmptyState
        title="No live run yet"
        detail="The daily runner has not scored Variant B for this session. Run it after the close and refresh."
        action={<Button size="sm" onClick={refresh}>Retry</Button>}
      />
    );
  }

  const counts = data.summary_counts ?? {};
  const alerts = data.market_regime?.drift_features_over_gate ?? 0;
  const alignedCount = (counts.ALIGNED_UP ?? 0) + (counts.ALIGNED_DOWN ?? 0);
  const bullishTop = rankedByVerdict(data.top_risers ?? [], 'rise').slice(0, 5);
  const avoidTop = rankedByVerdict(data.top_fallers ?? [], 'fall').slice(0, 5);

  return (
    <div className={predictionsPageClasses.stack}>
      <div style={{ display: 'flex', alignItems: 'flex-start', gap: 12, flexWrap: 'wrap' }}>
        <div>
          <h1 className="page-title">Predictions</h1>
          <p className="page-subtitle">Variant B — Champion · Next 5 sessions</p>
        </div>
        <div style={{ marginLeft: 'auto' }}>
          <PredictionGuide />
        </div>
      </div>

      <OutlookKpiRow
        rise={counts.RISE ?? 0}
        fall={counts.FALL ?? 0}
        aligned={alignedCount}
        alerts={alerts}
      />

      <div className="grid-2">
        <ExecCard
          title="Cleanest Bullish Setups (Top 5)"
          rows={bullishTop}
          side="rise"
          onSelect={(r) => openRow(r, 'rise')}
        />
        <ExecCard
          title="Strongest Avoids (Top 5)"
          rows={avoidTop}
          side="fall"
          onSelect={(r) => openRow(r, 'fall')}
        />
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <h2 className="section-title">5-Day Market Outlook</h2>
        <Tabs<OutlookTab>
          ariaLabel="Outlook tables"
          options={[
            { value: 'aligned', label: `High-Conviction Aligned (${alignedCount})` },
            { value: 'risers', label: `Top Risers · 5D (${counts.RISE ?? (data.top_risers ?? []).length})` },
            { value: 'fallers', label: `Top Fallers · 5D (${counts.FALL ?? (data.top_fallers ?? []).length})` },
          ]}
          value={tab}
          onChange={setTab}
        />
      </div>

      <SignalTableCard
        title={
          tab === 'aligned'
            ? 'High-Conviction Aligned — 5D and 20D Agree'
            : tab === 'risers'
              ? 'Top Likely to Rise (Next 5 Sessions)'
              : 'Top Likely to Fall (Next 5 Sessions)'
        }
        eyebrow="5-Day Outlook"
        rows={activeRows}
        side={activeSide}
        countLabel={`Showing ${activeRows.length} ${tab === 'aligned' ? 'aligned' : tab === 'risers' ? 'risers' : 'fallers'}`}
        emptyTitle={tab === 'aligned' ? 'No aligned names' : tab === 'risers' ? 'No risers' : 'No fallers'}
        onSelectSymbol={(r) => openRow(r, r.alignment === 'ALIGNED_DOWN' ? 'fall' : activeSide)}
      />

      <div className="muted" style={{ fontSize: 12 }}>
        Verdict is a read-only reading aid over the model’s alignment, flow and news context — it never changes a score or rank.
      </div>

      <StockDetailDrawer subject={subject} history={history} onClose={() => setSubject(null)} />
    </div>
  );
}
