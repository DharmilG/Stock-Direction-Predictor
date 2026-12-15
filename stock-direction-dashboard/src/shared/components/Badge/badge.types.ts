import type { ReactNode } from 'react';

export type BadgeTone = 'default' | 'solid' | 'rise' | 'fall' | 'caution' | 'dashed';

export interface BadgeProps {
  tone?: BadgeTone;
  title?: string | undefined;
  children: ReactNode;
}
