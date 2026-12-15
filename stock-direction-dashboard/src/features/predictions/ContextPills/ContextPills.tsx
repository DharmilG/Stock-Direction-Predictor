import { FLOW_TAG_LABELS } from '../../../shared/constants/copy';
import { cn } from '../../../shared/utils/cn';
import type { FlowTagPillProps, CatalystPillProps } from './contextPills.types';
import { flowDotClass } from './contextPills.styles';

const FLOW_TOOLTIP =
  'Read-only context overlay (v2.1 flow justification). It does not alter the score, rank or weights.';

export function FlowTagPill({ tag }: FlowTagPillProps) {
  const label = FLOW_TAG_LABELS[tag ?? ''] ?? 'Neutral Flow';
  const tone = flowDotClass(tag);
  const muted = !tag || tag === 'NEUTRAL';
  return (
    <span
      className={cn('dot-label', muted && 'muted-label')}
      title={`${FLOW_TOOLTIP} Tag: ${label}.`}
    >
      <span className={cn('dot', tone)} aria-hidden="true" />
      {label}
    </span>
  );
}

const CATALYST_TOOLTIP =
  'Read-only context overlay (Kev-4B). It does not alter the score or rank.';

function typeShort(type: string | null): string {
  if (!type) return '';
  const map: Record<string, string> = {
    order_or_contract_win: 'Order Win',
    capex_or_expansion: 'Capex',
    earnings_results: 'Results',
    ma_or_demerger: 'M&A',
    capital_action: 'Capital Action',
    regulatory_or_governance: 'Regulatory',
    routine_compliance: 'Routine',
  };
  return map[type] ?? type.replace(/_/g, ' ');
}

export function CatalystPill({ ctx }: CatalystPillProps) {
  if (!ctx || ctx.status === 'NO_RECENT_FILING') {
    return (
      <span className="dot-label muted-label" title={`${CATALYST_TOOLTIP} No filing in the last 5 sessions.`}>
        —
      </span>
    );
  }
  if (ctx.status === 'KEV_OFFLINE') {
    return (
      <span
        className="dot-label"
        title={`${CATALYST_TOOLTIP} Local model offline.${ctx.headline ? ` Latest filing: ${ctx.headline}` : ''}`}
      >
        <span className="dot dot-amber" aria-hidden="true" />
        Kev Offline
      </span>
    );
  }
  const dir = ctx.direction ?? 'neutral';
  const isRoutineNeutral = dir === 'neutral' && ctx.catalyst_type === 'routine_compliance';
  if (isRoutineNeutral) {
    return (
      <span
        className="dot-label muted-label"
        title={`${CATALYST_TOOLTIP}${ctx.headline ? ` Latest filing: ${ctx.headline}.` : ''} Routine compliance — no directional catalyst.`}
      >
        —
      </span>
    );
  }
  const tone = dir.includes('positive') ? 'dot-green' : dir.includes('negative') ? 'dot-red' : '';
  const nice = dir.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  const short = typeShort(ctx.catalyst_type);
  const label = short ? `${nice} · ${short}` : nice;
  const tip = [
    CATALYST_TOOLTIP,
    ctx.headline ? `Latest filing: ${ctx.headline}` : '',
    ctx.materiality != null ? `Materiality: ${ctx.materiality.toFixed(2)}` : '',
  ]
    .filter(Boolean)
    .join(' ');
  return (
    <span className="dot-label" title={tip}>
      <span className={cn('dot', tone)} aria-hidden="true" />
      {label}
    </span>
  );
}
