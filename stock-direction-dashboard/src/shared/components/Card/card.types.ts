import type { ReactNode } from 'react';

export interface CardProps {
  title?: string;
  eyebrow?: string;
  actions?: ReactNode;
  flush?: boolean;
  children: ReactNode;
}
