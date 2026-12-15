import type { ReactNode } from 'react';

export interface EmptyStateProps {
  title: string;
  detail?: string | undefined;
  action?: ReactNode | undefined;
}
