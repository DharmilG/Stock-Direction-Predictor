import { useCallback, useEffect, useRef, useState } from 'react';

export interface Resource<T> {
  data: T | null;
  loading: boolean;
  error: Error | null;
  refresh: () => void;
}

/** Fetch-on-mount resource with optional polling. Errors are first-class. */
export function useResource<T>(
  fetcher: () => Promise<T | null>,
  pollMs?: number,
): Resource<T> {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;

  const run = useCallback(async () => {
    try {
      const result = await fetcherRef.current();
      setData(result);
      setError(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause : new Error(String(cause)));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void run();
    if (!pollMs) return undefined;
    const id = window.setInterval(() => void run(), pollMs);
    return () => window.clearInterval(id);
  }, [run, pollMs]);

  const refresh = useCallback(() => {
    setLoading(true);
    void run();
  }, [run]);

  return { data, loading, error, refresh };
}
