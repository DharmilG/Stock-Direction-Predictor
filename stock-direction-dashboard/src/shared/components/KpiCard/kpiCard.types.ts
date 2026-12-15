export interface KpiCardProps {
  label: string;
  value: string;
  hint?: string;
  tone?: 'default' | 'rise' | 'fall' | 'caution';
}
