import { cn } from '../../utils/cn';
import type { StatusTone } from './statusPill.types';

const DOT_CLASSES: Record<StatusTone, string> = {
  ok: 'status-dot-ok',
  warn: 'status-dot-warn',
  bad: 'status-dot-bad',
  muted: '',
};

export function dotClassName(tone: StatusTone = 'muted'): string {
  return cn('status-dot', DOT_CLASSES[tone]);
}
