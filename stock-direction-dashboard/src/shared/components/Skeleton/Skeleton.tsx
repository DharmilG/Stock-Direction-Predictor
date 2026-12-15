import type { SkeletonProps } from './skeleton.types';
import { skeletonClasses, skeletonStyle } from './skeleton.styles';

export function Skeleton({ rows = 3, height = 16, label = 'Loading' }: SkeletonProps) {
  return (
    <div role="status" aria-label={label} style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className={skeletonClasses.root} style={skeletonStyle(height)} />
      ))}
    </div>
  );
}
