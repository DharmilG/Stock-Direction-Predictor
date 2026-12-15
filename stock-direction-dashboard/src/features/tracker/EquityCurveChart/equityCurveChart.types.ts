import type { EquityPoint } from '../../../shared/types/domain';

export interface EquityCurveChartProps {
  series: EquityPoint[];
  nextResolutionDate: string | null;
}
