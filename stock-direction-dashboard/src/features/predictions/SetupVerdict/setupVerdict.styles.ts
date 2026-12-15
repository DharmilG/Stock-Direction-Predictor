import type { VerdictTone } from './setupVerdict.types';

const DOT_CLASSES: Record<VerdictTone, string> = {
  green: 'dot-green',
  red: 'dot-red',
  amber: 'dot-amber',
  muted: '',
};

export function verdictDotClass(tone: VerdictTone): string {
  return DOT_CLASSES[tone];
}
