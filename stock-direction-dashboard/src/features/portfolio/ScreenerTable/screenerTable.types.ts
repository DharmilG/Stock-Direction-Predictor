import type { PredictionRow } from '../../../shared/types/domain';

export interface ScreenerTableProps {
  rows: PredictionRow[];
  onSelectSymbol: (row: PredictionRow) => void;
}
