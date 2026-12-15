export const skeletonClasses = {
  root: 'skeleton',
} as const;

export function skeletonStyle(height: number): { height: number } {
  return { height };
}
