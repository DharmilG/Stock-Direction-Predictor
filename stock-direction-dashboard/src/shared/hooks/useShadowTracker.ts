import { api } from '../api/client';
import type { Variant } from '../types/domain';
import { useResource } from './useResource';

/** Forward shadow-ledger aggregates (both variants when `both` data needed). */
export function useShadowTracker(variant: Variant = 'b') {
  const shadow = useResource(() => api.shadow(variant), 60_000);
  return { shadow, refresh: shadow.refresh };
}
