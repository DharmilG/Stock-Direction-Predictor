import type { CatalystContext, Driver, StockHistoryRow } from '../../../shared/types/domain';

export interface DrawerSubject {
  symbol: string;
  sector: string | null;
  lastClose: number | null;
  score5d: number | null;
  score20d: number | null;
  rank5d: number | null;
  rank20d: number | null;
  signal5d: string | null;
  weight: number | null;
  drivers: Driver[];
  flowTag?: string | null | undefined;
  catalyst?: CatalystContext | null | undefined;
  verdictLabel?: string | undefined;
}

export interface StockDetailDrawerProps {
  subject: DrawerSubject | null;
  history?: StockHistoryRow[];
  onClose: () => void;
}
