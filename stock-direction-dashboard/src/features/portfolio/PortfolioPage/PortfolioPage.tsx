import { useCallback, useEffect, useState } from 'react';
import { api } from '../../../shared/api/client';
import { Button } from '../../../shared/components/Button/Button';
import { EmptyState } from '../../../shared/components/EmptyState/EmptyState';
import { Skeleton } from '../../../shared/components/Skeleton/Skeleton';
import { usePortfolio } from '../../../shared/hooks/usePortfolio';
import type { PredictionRow, StockHistoryRow } from '../../../shared/types/domain';
import { SectorAllocationChart } from '../SectorAllocationChart/SectorAllocationChart';
import { ScreenerTable } from '../ScreenerTable/ScreenerTable';
import { StockDetailDrawer } from '../StockDetailDrawer/StockDetailDrawer';
import type { DrawerSubject } from '../StockDetailDrawer/stockDetailDrawer.types';
import { computeVerdict } from '../../predictions/SetupVerdict/verdict';
import { TargetBookTable } from '../TargetBookTable/TargetBookTable';
import type { PortfolioPageProps } from './portfolioPage.types';
import { portfolioPageClasses } from './portfolioPage.styles';

function toSubject(row: PredictionRow): DrawerSubject {
  const verdict = computeVerdict({
    alignment: row.alignment,
    flowTag: row.flow_tag,
    catalystDirection: row.catalyst_context?.direction ?? null,
    side: (row.score_5d ?? row.champion_score ?? 0) >= 0 ? 'rise' : 'fall',
  });
  return {
    verdictLabel: verdict.label,
    symbol: row.symbol,
    sector: row.sector,
    lastClose: row.last_close,
    score5d: row.score_5d,
    score20d: row.champion_score,
    rank5d: row.rank_5d,
    rank20d: row.rank,
    signal5d: row.signal_5d ?? row.signal,
    weight: row.target_portfolio_weight,
    drivers: row.drivers ?? [],
    flowTag: row.flow_tag,
    catalyst: row.catalyst_context ?? null,
  };
}

export function PortfolioPage({ onDecisionDate }: PortfolioPageProps) {
  const { portfolio, latest, refresh } = usePortfolio('b');
  const [subject, setSubject] = useState<DrawerSubject | null>(null);
  const [history, setHistory] = useState<StockHistoryRow[]>([]);

  useEffect(() => {
    onDecisionDate?.(portfolio.data?.decision_date ?? latest.data?.decision_date ?? null);
  }, [portfolio.data, latest.data, onDecisionDate]);

  const openRow = useCallback((row: PredictionRow) => {
    setSubject(toSubject(row));
    setHistory([]);
    api
      .stock(row.symbol)
      .then((stock) => {
        if (stock) setHistory(stock.shadow_history ?? []);
      })
      .catch(() => undefined);
  }, []);

  if (portfolio.loading && !portfolio.data) {
    return <Skeleton rows={8} height={22} label="Loading portfolio" />;
  }
  if (portfolio.error) {
    return (
      <div className="error-state" role="alert">
        <strong>Portfolio unavailable.</strong>
        <span>{portfolio.error.message}</span>
        <Button size="sm" onClick={refresh}>Retry</Button>
      </div>
    );
  }
  if (!portfolio.data) {
    return (
      <EmptyState
        title="No portfolio run yet"
        detail="The daily runner has not produced a Variant B book for this session."
        action={<Button size="sm" onClick={refresh}>Retry</Button>}
      />
    );
  }

  const bookRows = portfolio.data.member_detail ?? [];
  const screenerRows = latest.data?.predictions ?? [];

  return (
    <div className={portfolioPageClasses.stack}>
      <h1 className="page-title">Portfolio &amp; Screener</h1>
      <TargetBookTable rows={bookRows} onSelectSymbol={openRow} />
      <SectorAllocationChart sectorTotals={portfolio.data.sector_totals ?? {}} />
      <ScreenerTable rows={screenerRows} onSelectSymbol={openRow} />
      <StockDetailDrawer
        subject={subject}
        history={history}
        onClose={() => setSubject(null)}
      />
    </div>
  );
}
