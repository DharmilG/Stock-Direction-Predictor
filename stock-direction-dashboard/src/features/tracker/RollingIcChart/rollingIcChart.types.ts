import type { PerDayPoint } from '../../../shared/types/domain';

export interface RollingIcChartProps {
  points: PerDayPoint[];
  note?: string | undefined;
}
