import type { ReactNode } from 'react';
import type { RoutePath } from '../../shared/constants/copy';

export interface AppShellProps {
  route: RoutePath;
  onNavigate: (path: RoutePath) => void;
  decisionDate: string | null;
  vixLabel: string | null;
  onRefresh: () => void;
  refreshing?: boolean;
  children: ReactNode;
}
