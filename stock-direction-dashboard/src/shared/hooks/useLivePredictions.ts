import { api } from '../api/client';
import type { Variant } from '../types/domain';
import { useResource } from './useResource';

/** Latest cross-section + 5-day summary for one engine variant. */
export function useLivePredictions(variant: Variant = 'b') {
  const latest = useResource(() => api.latest(variant, 200), 60_000);
  const summary = useResource(() => api.summary5d(variant), 60_000);
  const refresh = () => {
    latest.refresh();
    summary.refresh();
  };
  return { latest, summary, refresh };
}
