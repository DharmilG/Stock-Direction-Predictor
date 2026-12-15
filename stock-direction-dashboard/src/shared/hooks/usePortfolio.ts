import { api } from '../api/client';
import type { Variant } from '../types/domain';
import { useResource } from './useResource';

/** Target book + full screener cross-section for one engine variant. */
export function usePortfolio(variant: Variant = 'b') {
  const portfolio = useResource(() => api.portfolio(variant), 60_000);
  const latest = useResource(() => api.latest(variant, 500), 60_000);
  const refresh = () => {
    portfolio.refresh();
    latest.refresh();
  };
  return { portfolio, latest, refresh };
}
