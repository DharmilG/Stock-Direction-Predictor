import type { ReactNode } from 'react';

export interface DrawerProps {
  open: boolean;
  title: string;
  subtitle?: string | undefined;
  onClose: () => void;
  children: ReactNode;
}
