import type { EmptyStateProps } from './emptyState.types';
import { emptyStateClasses } from './emptyState.styles';

export function EmptyState({ title, detail, action }: EmptyStateProps) {
  return (
    <div className={emptyStateClasses.root}>
      <div className={emptyStateClasses.title}>{title}</div>
      {detail && <div className={emptyStateClasses.detail}>{detail}</div>}
      {action}
    </div>
  );
}
