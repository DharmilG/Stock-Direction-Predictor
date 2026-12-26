/**
 * Typed read-only client for /dashboard/v2/live/*.
 * GET only — the workstation never triggers inference, training or fetches.
 */
import type {
  Envelope,
  HealthData,
  LatestData,
  PortfolioBook,
  PostMortemData,
  ShadowData,
  StockData,
  Summary5dData,
  Variant,
} from '../types/domain';

const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)
  ?.replace(/\/+$/, '') ?? '';

export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status = 0) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function getEnvelope<T>(path: string): Promise<Envelope<T>> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, {
      headers: { Accept: 'application/json' },
      credentials: 'omit',
      cache: 'no-store',
    });
  } catch {
    throw new ApiError(
      BASE
        ? `Cannot reach the API at ${BASE}.`
        : 'Cannot reach the API. Start it with: uvicorn stockml.api.server:app --port 8000',
      0,
    );
  }
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (body?.detail) detail = String(body.detail);
    } catch {
      /* keep the status text */
    }
    throw new ApiError(detail, response.status);
  }
  return (await response.json()) as Envelope<T>;
}

async function getData<T>(path: string): Promise<T | null> {
  const envelope = await getEnvelope<T>(path);
  return envelope.data;
}

export const api = {
  latest: (variant: Variant = 'b', limit = 200) =>
    getData<LatestData>(
      `/dashboard/v2/live/latest?variant=${variant}&limit=${limit}`,
    ),
  summary5d: (variant: Variant = 'b') =>
    getData<Summary5dData>(`/dashboard/v2/live/summary-5d?variant=${variant}`),
  portfolio: (variant: Variant = 'b') =>
    getData<PortfolioBook>(
      `/dashboard/v2/live/portfolio?variant=${variant}`,
    ),
  shadow: (variant: Variant = 'b') =>
    getData<ShadowData>(
      `/dashboard/v2/live/shadow-performance?variant=${variant}`,
    ),
  health: () => getData<HealthData>('/dashboard/v2/live/health'),
  postMortem: (variant: Variant = 'b') =>
    getData<PostMortemData>(
      `/dashboard/v2/live/post-mortem?variant=${variant}`,
    ),
  stock: (symbol: string) =>
    getData<StockData>(
      `/dashboard/v2/live/stock/${encodeURIComponent(symbol)}`,
    ),
};
