import { Badge } from '../Badge/Badge';
import type { BadgeTone } from '../Badge/badge.types';
import type { StatusPillProps, StatusTone } from './statusPill.types';
import { dotClassName } from './statusPill.styles';

const TONE_TO_BADGE: Record<StatusTone, BadgeTone> = {
  ok: 'rise',
  warn: 'caution',
  bad: 'fall',
  muted: 'default',
};

export function StatusPill({ label, tone = 'muted', title }: StatusPillProps) {
  return (
    <Badge tone={TONE_TO_BADGE[tone]} title={title}>
      <span className={dotClassName(tone)} aria-hidden="true" />
      {label}
    </Badge>
  );
}
