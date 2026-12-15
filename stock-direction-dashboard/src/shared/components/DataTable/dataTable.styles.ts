import { cn } from '../../utils/cn';

export const dataTableClasses = {
  wrap: 'table-wrap',
  table: 'data-table',
  clickableRow: 'clickable',
  alignRight: 'align-right',
} as const;

export function thClassName(align?: 'left' | 'right'): string {
  return cn(align === 'right' && dataTableClasses.alignRight);
}
