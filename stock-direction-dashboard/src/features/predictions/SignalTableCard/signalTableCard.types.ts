import type { SummaryRow } from '../../../shared/types/domain';

export interface SignalTableCardProps {
  title: string;
  eyebrow: string;
  rows: SummaryRow[];
  countLabel: string;
  emptyTitle: string;
  side: 'rise' | 'fall';
  onSelectSymbol: (row: SummaryRow) => void;
}
