import type { PredictionRow } from '../../../shared/types/domain';

export interface TargetBookTableProps {
  rows: PredictionRow[];
  onSelectSymbol: (row: PredictionRow) => void;
}
