import type { BadgeProps } from './badge.types';
import { badgeClassName } from './badge.styles';

export function Badge({ tone = 'default', title, children }: BadgeProps) {
  return (
    <span className={badgeClassName(tone)} title={title}>
      {children}
    </span>
  );
}
