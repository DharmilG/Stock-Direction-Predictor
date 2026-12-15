import { Drawer } from '../../../shared/components/Drawer/Drawer';
import { EmptyState } from '../../../shared/components/EmptyState/EmptyState';
import { KpiCard } from '../../../shared/components/KpiCard/KpiCard';
import { SIGNAL_LABELS } from '../../../shared/constants/copy';
import type { Driver, StockHistoryRow } from '../../../shared/types/domain';
import { driverLabel } from '../../../shared/utils/driverLabels';
import { formatDate, formatInr, formatPct, formatScore, scoreClass } from '../../../shared/utils/format';
import { CatalystPill, FlowTagPill } from '../../predictions/ContextPills/ContextPills';
import type { StockDetailDrawerProps } from './stockDetailDrawer.types';

function driverBars(drivers: Driver[], sign: 1 | -1, maxAbs: number) {
  const list = drivers
    .filter((d) => (sign > 0 ? d.contribution > 0 : d.contribution < 0))
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 3);
  if (!list.length) return <div className="muted" style={{ fontSize: 12 }}>None in top attribution</div>;
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      {list.map((d) => (
        <div key={d.feature} style={{ display: 'grid', gridTemplateColumns: '1fr 72px 56px', gap: 8, alignItems: 'center', fontSize: 12.5 }}>
          <span className="driver-cell">{driverLabel(d.feature)}</span>
          <span className="bar-track" aria-hidden="true">
            <span
              className="bar-fill"
              style={{
                width: `${Math.min(100, (Math.abs(d.contribution) / Math.max(maxAbs, 1e-9)) * 100)}%`,
                background: sign > 0 ? 'var(--rise-dot)' : 'var(--fall-dot)',
              }}
            />
          </span>
          <span className={`num ${scoreClass(d.contribution)}`} style={{ textAlign: 'right' }}>
            {formatScore(d.contribution)}
          </span>
        </div>
      ))}
    </div>
  );
}

export function StockDetailDrawer({ subject, history, onClose }: StockDetailDrawerProps) {
  if (!subject) {
    return <Drawer open={false} title="" onClose={onClose}> </Drawer>;
  }
  const positive = subject.drivers.filter((d) => d.contribution > 0);
  const negative = subject.drivers.filter((d) => d.contribution < 0);
  const maxAbs = Math.max(1e-9, ...subject.drivers.map((d) => Math.abs(d.contribution)));
  const topDriver = [...subject.drivers].sort(
    (a, b) => Math.abs(b.contribution) - Math.abs(a.contribution),
  )[0];
  return (
    <Drawer
      open
      title={subject.symbol}
      subtitle={subject.sector ?? undefined}
      onClose={onClose}
    >
      <div className="kpi-row" style={{ gridTemplateColumns: 'repeat(2, minmax(0,1fr))' }}>
        <KpiCard label="Last Close" value={formatInr(subject.lastClose)} />
        <KpiCard label="5D Signal" value={SIGNAL_LABELS[subject.signal5d ?? ''] ?? subject.signal5d ?? '—'} />
        <KpiCard label="5D Score" value={formatScore(subject.score5d)} tone={subject.score5d != null && subject.score5d > 0 ? 'rise' : subject.score5d != null && subject.score5d < 0 ? 'fall' : 'default'} />
        <KpiCard label="20D Score" value={formatScore(subject.score20d)} />
        <KpiCard label="5D Rank" value={subject.rank5d != null ? `#${subject.rank5d}` : '—'} />
        <KpiCard label="20D Rank" value={subject.rank20d != null ? `#${subject.rank20d}` : '—'} />
        <KpiCard label="Target Weight" value={formatPct(subject.weight)} />
      </div>

      <section aria-label="Verdict summary">
        <p style={{ margin: 0, fontSize: 13.5, lineHeight: 1.55 }}>
          <strong>Why {subject.symbol} ranked {subject.rank5d != null ? `#${subject.rank5d}` : 'here'}:</strong>{' '}
          {subject.verdictLabel ? `${subject.verdictLabel}. ` : ''}
          {topDriver
            ? `Strongest signal: ${driverLabel(topDriver.feature)} (${formatScore(topDriver.contribution)}). `
            : ''}
          {subject.catalyst?.headline
            ? `Latest filing: ${subject.catalyst.headline}.`
            : 'No recent filing to explain the move.'}
        </p>
      </section>

      <section aria-label="Flow and news check">
        <h4 className="section-title" style={{ fontSize: 13, marginBottom: 8 }}>Flow &amp; News Check</h4>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <FlowTagPill tag={subject.flowTag} />
          <CatalystPill ctx={subject.catalyst} />
        </div>
        {subject.catalyst?.headline && (
          <p className="muted" style={{ margin: '8px 0 0', fontSize: 12.5 }}>
            Latest filing: {subject.catalyst.headline}
            {subject.catalyst.catalyst_type ? ` · ${subject.catalyst.catalyst_type.replace(/_/g, ' ')}` : ''}
          </p>
        )}
      </section>

      <section aria-label="Feature drivers">
        <h4 className="section-title" style={{ fontSize: 13, marginBottom: 8 }}>Top Drivers</h4>
        {subject.drivers.length ? (
          <div className="grid-2">
            <div>
              <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>Top 3 Bullish Drivers</div>
              {driverBars(positive, 1, maxAbs)}
            </div>
            <div>
              <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>Top 3 Bearish Drivers</div>
              {driverBars(negative, -1, maxAbs)}
            </div>
          </div>
        ) : (
          <EmptyState
            title="No attribution stored"
            detail="Variant B live rows do not carry per-feature attribution; the score itself is unaffected."
          />
        )}
      </section>

      <section aria-label="Forward ledger history">
        <h4 className="section-title" style={{ fontSize: 13, marginBottom: 8 }}>Forward Ledger History</h4>
        {history?.length ? (
          <div className="table-wrap">
            <table className="data-table" aria-label="Forward ledger history">
              <thead>
                <tr>
                  <th>Decision</th>
                  <th className="align-right">20D Score</th>
                  <th className="align-right">Actual 20D</th>
                </tr>
              </thead>
              <tbody>
                {history.slice(-8).reverse().map((h: StockHistoryRow, i) => (
                  <tr key={`${h.decision_date}-${i}`}>
                    <td>{formatDate(h.decision_date)}</td>
                    <td className="align-right"><span className="num">{formatScore(h.champion_score)}</span></td>
                    <td className="align-right">
                      <span className="num">{h.r_raw_h20 != null ? formatPct(h.r_raw_h20) : 'Pending'}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState title="No graded history yet" detail="Rows grade after their 5-day (T+6) and 20-day (T+21) horizons trade." />
        )}
      </section>
    </Drawer>
  );
}
