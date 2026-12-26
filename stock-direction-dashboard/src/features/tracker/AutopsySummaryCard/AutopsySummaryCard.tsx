import { Card } from '../../../shared/components/Card/Card';
import { EmptyState } from '../../../shared/components/EmptyState/EmptyState';
import { formatBps, formatInt, formatScore } from '../../../shared/utils/format';
import type { AutopsySummaryCardProps } from './autopsySummaryCard.types';
import { autopsyClasses, REASON_LABELS, REASON_ORDER } from './autopsySummaryCard.styles';

export function AutopsySummaryCard({ summary, variantLabel }: AutopsySummaryCardProps) {
  const reasons = REASON_ORDER.map((code) => ({
    code,
    label: REASON_LABELS[code] ?? code,
    count: summary.miss_reason_counts?.[code] ?? 0,
  })).filter((r) => r.count > 0);
  const max = Math.max(1, ...reasons.map((r) => r.count));
  const pct = (v: number | null) => (v == null ? '—' : `${v.toFixed(1)}%`);

  return (
    <Card
      title="Post-Mortem Autopsy"
      eyebrow={`${variantLabel} · resolved active predictions`}
      actions={
        <span className="num" style={{ fontSize: 13 }}>
          {formatInt(summary.correct_count)} Correct / {formatInt(summary.wrong_count)} Wrong
        </span>
      }
    >
      {summary.total_resolved_active === 0 ? (
        <EmptyState
          title="No graded active predictions yet"
          detail="The autopsy fills in as 5-day cohorts resolve."
        />
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'flex', gap: 20, flexWrap: 'wrap', fontSize: 13 }}>
            <span>
              <span className="muted">Hit rate (all days) </span>
              <span className="num">{pct(summary.all_days_hit_rate_pct ?? summary.hit_rate_pct)}</span>
            </span>
            <span>
              <span className="muted">Normal days (no filing shock) </span>
              <span className="num">{pct(summary.normal_days_hit_rate_pct)}</span>
            </span>
            <span>
              <span className="muted">Rank IC </span>
              <span className="num">{formatScore(summary.rank_ic)}</span>
            </span>
            <span>
              <span className="muted">Avg hit </span>
              <span className="num pos">{formatBps(summary.mean_hit_return_bps)}</span>
            </span>
            <span>
              <span className="muted">Avg miss </span>
              <span className="num neg">{formatBps(summary.mean_miss_return_bps)}</span>
            </span>
          </div>

          {summary.verdict_breakdown && (
            <div style={{ display: 'flex', gap: 20, flexWrap: 'wrap', fontSize: 12.5 }}>
              {(['Clean Bullish / Strong Avoid', 'Warned setups'] as const).map((label, i) => {
                const key = i === 0 ? 'clean_vs_strong' : 'warned';
                const g = summary.verdict_breakdown?.[key];
                return (
                  <span key={label}>
                    <span className="muted">{label}: </span>
                    <span className="num">
                      {g ? `${g.correct}/${g.rows}` : '—'}
                      {g?.hit_rate_pct != null ? ` (${g.hit_rate_pct.toFixed(1)}%)` : ''}
                    </span>
                  </span>
                );
              })}
            </div>
          )}

          <div aria-label="Miss reason breakdown">
            <div className="card-eyebrow" style={{ marginBottom: 4 }}>Why Misses Failed</div>
            {reasons.length ? (
              reasons.map((r) => (
                <div key={r.code} className={autopsyClasses.reasonRow}>
                  <span>{r.label}</span>
                  <span className={autopsyClasses.reasonTrack}>
                    <span
                      className={autopsyClasses.reasonFill}
                      style={{ width: `${(r.count / max) * 100}%` }}
                    />
                  </span>
                  <span className="num" style={{ textAlign: 'right' }}>{r.count}</span>
                </div>
              ))
            ) : (
              <div className="muted" style={{ fontSize: 12.5 }}>No misses to explain.</div>
            )}
          </div>
        </div>
      )}
    </Card>
  );
}
