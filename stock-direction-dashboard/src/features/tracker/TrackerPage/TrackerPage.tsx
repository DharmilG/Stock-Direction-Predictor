import { useEffect, useRef, useState } from 'react';
import { Button } from '../../../shared/components/Button/Button';
import { Card } from '../../../shared/components/Card/Card';
import { EmptyState } from '../../../shared/components/EmptyState/EmptyState';
import { Skeleton } from '../../../shared/components/Skeleton/Skeleton';
import { Tabs } from '../../../shared/components/Tabs/Tabs';
import { useShadowTracker } from '../../../shared/hooks/useShadowTracker';
import type { Variant } from '../../../shared/types/domain';
import { formatDate } from '../../../shared/utils/format';
import { AutopsySummaryCard } from '../AutopsySummaryCard/AutopsySummaryCard';
import { EquityCurveChart } from '../EquityCurveChart/EquityCurveChart';
import { GradedLogTable } from '../GradedLogTable/GradedLogTable';
import { RollingIcChart } from '../RollingIcChart/RollingIcChart';
import { ScoreOutcomeChart } from '../ScoreOutcomeChart/ScoreOutcomeChart';
import { TrackerKpiRow } from '../TrackerKpiRow/TrackerKpiRow';
import type { TrackerPageProps } from './trackerPage.types';
import { trackerPageClasses } from './trackerPage.styles';

export function TrackerPage(_props: TrackerPageProps) {
  const [variant, setVariant] = useState<Variant>('b');
  const autoSwitched = useRef(false);
  const trackerB = useShadowTracker('b');
  const trackerA = useShadowTracker('a');
  const active = variant === 'b' ? trackerB : trackerA;
  const data = active.shadow.data;
  const postMortem = active.postMortem.data;

  // Default to whichever engine has graded rows with real outcomes, once.
  useEffect(() => {
    if (autoSwitched.current) return;
    const bOutcomes = (trackerB.shadow.data?.graded_log ?? []).filter((r) => r.outcome != null).length;
    const aOutcomes = (trackerA.shadow.data?.graded_log ?? []).filter((r) => r.outcome != null).length;
    if (bOutcomes === 0 && aOutcomes > 0 && trackerB.shadow.data && trackerA.shadow.data) {
      autoSwitched.current = true;
      setVariant('a');
    }
  }, [trackerB.shadow.data, trackerA.shadow.data]);

  if (active.shadow.loading && !data) {
    return <Skeleton rows={10} height={22} label="Loading tracker" />;
  }
  if (active.shadow.error) {
    return (
      <div className="error-state" role="alert">
        <strong>Tracker unavailable.</strong>
        <span>{active.shadow.error.message}</span>
        <Button size="sm" onClick={active.refresh}>Retry</Button>
      </div>
    );
  }
  if (!data) {
    return (
      <EmptyState
        title="No shadow ledger yet"
        detail="The tracker fills in as live horizons resolve."
        action={<Button size="sm" onClick={active.refresh}>Retry</Button>}
      />
    );
  }

  const realised5 = data.realised_h5 ?? null;
  // Resolved = graded rows with a real outcome (matches the Why table);
  // pending = ledger rows still awaiting ANY resolution.
  const gradedRows = postMortem?.records ?? data.graded_log ?? [];
  const resolved = gradedRows.filter((r) => r.outcome != null).length
    || (data.graded_log?.length ?? 0);
  const pending = Math.max(
    0,
    (data.ledger_rows ?? 0) - (data.resolved_rows_h5 ?? 0),
  );
  const bCountdown =
    variant === 'b' && !(data.graded_log ?? []).some((r) => r.outcome != null)
      ? data.first_gradeable_h5_date
        ? `First 5-day grade unlocks ${formatDate(data.first_gradeable_h5_date)} — Variant B rows before M8 stored returns only, no 5-day scores to grade.`
        : 'First 5-day grade unlocks with the first post-M8 decision date (T+6 sessions) — Variant B rows before M8 stored returns only.'
      : undefined;
  const bPendingNote = bCountdown;

  return (
    <div className={trackerPageClasses.stack}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <div>
          <h1 className="page-title">Accuracy Tracker</h1>
          <p className="page-subtitle">How live predictions actually perform as horizons resolve</p>
        </div>
        <div style={{ marginLeft: 'auto' }}>
          <Tabs<Variant>
            ariaLabel="Tracker engine"
            options={[
              { value: 'b', label: 'Variant B — Champion' },
              { value: 'a', label: 'Variant A — Legacy' },
            ]}
            value={variant}
            onChange={setVariant}
          />
        </div>
      </div>

      {bPendingNote && (
        <Card eyebrow="Graded History Overview" title="Variant B Countdown">
          <p style={{ margin: 0, fontSize: 13 }}>{bPendingNote}</p>
        </Card>
      )}

      <TrackerKpiRow
        cum5dIc={realised5?.rank_ic_mean ?? null}
        hitRate={realised5?.directional_hit_rate ?? null}
        paperCagr={data.paper_cagr}
        benchCagr={data.paper_bench_cagr}
        resolvedCount={resolved}
        pendingCount={pending}
      />

      <EquityCurveChart
        series={data.equity_series ?? []}
        nextResolutionDate={data.next_resolution_date ?? null}
      />

      <div className="grid-2">
        <RollingIcChart points={data.per_day_h5 ?? []} note={bPendingNote} />
        <ScoreOutcomeChart quintiles={data.quintile_outcome ?? []} />
      </div>

      {postMortem?.summary && (
        <AutopsySummaryCard
          summary={postMortem.summary}
          variantLabel={variant === 'b' ? 'Variant B' : 'Variant A'}
        />
      )}
      <GradedLogTable rows={postMortem?.records ?? data.graded_log ?? []} />
    </div>
  );
}
