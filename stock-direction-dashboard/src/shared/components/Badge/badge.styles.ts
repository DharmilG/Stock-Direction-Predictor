import { cn } from '../../utils/cn';
import type { BadgeTone } from './badge.types';

const TONE_CLASSES: Record<BadgeTone, string> = {
  default: '',
  solid: 'badge-solid',
  rise: 'badge-rise',
  fall: 'badge-fall',
  caution: 'badge-caution',
  dashed: 'badge-dashed',
};

export function badgeClassName(tone: BadgeTone = 'default'): string {
  return cn('badge', TONE_CLASSES[tone]);
}
