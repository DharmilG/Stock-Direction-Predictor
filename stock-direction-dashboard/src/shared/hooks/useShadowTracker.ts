import { api } from '../api/client';
import type { Variant } from '../types/domain';
import { useResource } from './useResource';

/** Forward shadow-ledger aggregates + M8.1 post-mortem autopsy. */
export function useShadowTracker(variant: Variant = 'b') {
  const shadow = useResource(() => api.shadow(variant), 60_000);
  const postMortem = useResource(() => api.postMortem(variant), 60_000);
  const refresh = () => {
    shadow.refresh();
    postMortem.refresh();
  };
  return { shadow, postMortem, refresh };
}
