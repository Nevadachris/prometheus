/** Fetch a JSON endpoint, and keep it fresh.
 *
 * The panels that read REST endpoints (goals, background mind) all want the
 * same three behaviours: load once on mount, reload immediately when the
 * WebSocket says the underlying thing changed, and otherwise reload on a slow
 * floor so a missed event cannot leave the panel stale forever. This is that,
 * in one place.
 *
 * Routes in this API answer with `{"error": ...}` rather than an HTTP error
 * when the loop is not initialized, so that shape is treated as an error too.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { useEntityStore } from '../stores/entityStore';

interface EndpointResult<T> {
  data: T | null;
  error: string | null;
  reload: () => Promise<void>;
}

export function useEndpoint<T>(
  url: string,
  refreshKey: unknown = null,
  tickThrottleMs = 20_000,
): EndpointResult<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const lastTickTime = useEntityStore((s) => s.lastTickTime);
  const lastPollRef = useRef(0);
  const mountedRef = useRef(true);

  const reload = useCallback(async () => {
    try {
      const res = await fetch(url);
      const payload = (await res.json()) as T & { error?: string };
      if (!mountedRef.current) return;
      if (payload && typeof payload === 'object' && payload.error) {
        setError(String(payload.error));
        return;
      }
      setError(null);
      setData(payload);
    } catch {
      if (mountedRef.current) setError('unreachable');
    }
  }, [url]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // On mount, and whenever the caller's refresh key changes (an event arrived).
  useEffect(() => {
    let cancelled = false;
    (async () => {
      if (!cancelled) await reload();
    })();
    return () => {
      cancelled = true;
    };
  }, [reload, refreshKey]);

  // Ticks move goal progress and background totals too, but far too often to
  // refetch on each one — this is the floor, not the primary signal.
  useEffect(() => {
    if (!lastTickTime) return;
    const now = Date.now();
    if (now - lastPollRef.current <= tickThrottleMs) return;
    lastPollRef.current = now;
    let cancelled = false;
    (async () => {
      if (!cancelled) await reload();
    })();
    return () => {
      cancelled = true;
    };
  }, [lastTickTime, reload, tickThrottleMs]);

  return { data, error, reload };
}
