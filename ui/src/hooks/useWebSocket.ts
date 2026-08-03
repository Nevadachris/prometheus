/** WebSocket hook with auto-reconnect and state sync. */

import { useEffect, useRef, useCallback } from 'react';
import { useEntityStore } from '../stores/entityStore';
import type {
  BackgroundEntry,
  BackgroundEntryKind,
  ConsciousnessState,
  GoalStatus,
  StreamEntry,
} from '../types/entity';

const WS_URL = `ws://${window.location.hostname}:${window.location.port || '8000'}/ws/consciousness`;
const RECONNECT_DELAYS = [1000, 2000, 4000, 8000, 16000];

let idCounter = 0;
function nextId(): string {
  return `entry-${Date.now()}-${++idCounter}`;
}

// Dedup tracker: maps content hash to timestamp to prevent duplicate entity messages
const recentEntityMessages = new Map<string, number>();
const DEDUP_WINDOW_MS = 10_000;

function isDuplicateEntityMessage(content: string): boolean {
  // Clean up old entries
  const now = Date.now();
  for (const [key, ts] of recentEntityMessages) {
    if (now - ts > DEDUP_WINDOW_MS) recentEntityMessages.delete(key);
  }
  // Normalize: trim and take first 100 chars for matching truncated duplicates
  const key = content.trim().slice(0, 100);
  if (recentEntityMessages.has(key)) return true;
  recentEntityMessages.set(key, now);
  return false;
}

/** Turn a `background.*` / `identity.*` payload into a feed entry. */
function toBackgroundEntry(
  type: string,
  data: Record<string, unknown>,
): BackgroundEntry {
  const subtype = String(data.subtype ?? 'cycle');
  const kind: BackgroundEntryKind =
    type === 'identity' ? 'identity' : (subtype as BackgroundEntryKind);
  const seconds = typeof data.timestamp === 'number' ? data.timestamp * 1000 : Date.now();

  return {
    id: nextId(),
    kind,
    subtype,
    cycle: typeof data.cycle === 'number' ? data.cycle : 0,
    timestamp: seconds,
    origin: data.origin as string | undefined,
    content: (data.content ?? data.summary) as string | undefined,
    themes: data.themes as string[] | undefined,
    insights: data.insights as string[] | undefined,
    emotionalTone: data.emotional_tone as string | undefined,
    conceptNames: data.concept_names as string[] | undefined,
    conceptsAdded: data.concepts_added as number | undefined,
    relationsAdded: data.relations_added as number | undefined,
    episodeCount: data.episode_count as number | undefined,
    mutationCount: data.mutation_count as number | undefined,
    rejectedCount: data.rejected_count as number | undefined,
    kinds: data.kinds as string[] | undefined,
    field: data.field as string | undefined,
    detail: data.detail as string | undefined,
    before: data.before,
    after: data.after,
    rejected: data.rejected as string | undefined,
    episodeIds: data.episode_ids as string[] | undefined,
    phase: data.phase as string | undefined,
    error: data.error as string | undefined,
  };
}

export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null);
  const retriesRef = useRef(0);
  const connectingRef = useRef(false);
  const {
    setConnected,
    setState,
    addStreamEntry,
    addChatMessage,
    addActivity,
    pushDriveSnapshot,
    setLastTickTime,
    addBackgroundEntry,
    addGoalEvent,
  } = useEntityStore();

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;
    if (connectingRef.current) return;
    connectingRef.current = true;

    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => {
      setConnected(true);
      retriesRef.current = 0;
      connectingRef.current = false;
    };

    ws.onclose = () => {
      setConnected(false);
      connectingRef.current = false;
      wsRef.current = null;
      const delay = RECONNECT_DELAYS[Math.min(retriesRef.current, RECONNECT_DELAYS.length - 1)];
      retriesRef.current++;
      setTimeout(connect, delay);
    };

    ws.onerror = () => {
      connectingRef.current = false;
      ws.close();
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        handleMessage(msg);
      } catch {
        // ignore parse errors
      }
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleMessage = useCallback((msg: { type: string; data: unknown }) => {
    const { type, data } = msg;

    if (type === 'initial_state' || type === 'tick') {
      const s = data as ConsciousnessState;
      setState(s);
      pushDriveSnapshot(s.drives);
      setLastTickTime(Date.now());

      if (type === 'tick' && s.current_thought) {
        addStreamEntry({
          id: nextId(),
          type: 'thought',
          content: s.current_thought,
          timestamp: Date.now(),
          mood: s.mood,
          drive: s.dominant_drive ?? undefined,
        });
      }

      if (type === 'tick' && s.last_action && s.last_action !== 'wait') {
        addActivity({
          id: nextId(),
          action_type: s.last_action,
          result: s.last_action_result ?? undefined,
          timestamp: Date.now(),
          drive_satisfied: s.dominant_drive ?? undefined,
        });

        // If last action was a message, add it as an entity chat message (with dedup)
        if (s.last_action === 'message' && s.last_action_result) {
          const msgContent = s.last_action_result.replace(/^Sent message:\s*/i, '');
          if (msgContent && !isDuplicateEntityMessage(msgContent)) {
            addChatMessage({
              id: nextId(),
              role: 'entity',
              content: msgContent,
              timestamp: Date.now(),
              mood: s.mood,
            });
          }
        }
      }
    }

    if (type === 'thought') {
      const d = data as { content?: string; thought_type?: string; mood?: string };
      addStreamEntry({
        id: nextId(),
        type: (d.thought_type as StreamEntry['type']) || 'thought',
        content: d.content || '',
        timestamp: Date.now(),
        mood: d.mood,
      });
    }

    if (type === 'dream') {
      const d = data as { content?: string; themes?: string[] };
      addStreamEntry({
        id: nextId(),
        type: 'dream',
        content: d.content || 'Dreaming...',
        timestamp: Date.now(),
      });
    }

    if (type === 'drive_threshold') {
      const d = data as { drive?: string; value?: number };
      addStreamEntry({
        id: nextId(),
        type: 'system',
        content: `Drive threshold crossed: ${d.drive} (${((d.value ?? 0) * 100).toFixed(0)}%)`,
        timestamp: Date.now(),
        drive: d.drive,
      });
    }

    if (type === 'chat_response') {
      const d = data as { content?: string; mood?: string };
      if (d.content && !isDuplicateEntityMessage(d.content)) {
        addChatMessage({
          id: nextId(),
          role: 'entity',
          content: d.content,
          timestamp: Date.now(),
          mood: d.mood,
        });
        // Also add to stream
        addStreamEntry({
          id: nextId(),
          type: 'message',
          content: d.content,
          timestamp: Date.now(),
          mood: d.mood,
        });
      }
    }

    if (type === 'goal') {
      const d = data as {
        subtype?: string; goal_id?: string; title?: string;
        status?: GoalStatus; reason?: string;
      };
      addGoalEvent({
        id: nextId(),
        subtype: d.subtype || 'updated',
        goal_id: d.goal_id || '',
        title: d.title,
        status: d.status,
        reason: d.reason,
        timestamp: Date.now(),
      });
      // Spawning and status changes are events worth seeing in the stream —
      // selection happens every think-tick and would drown it.
      if (d.subtype === 'spawned' || d.subtype === 'status_changed') {
        addStreamEntry({
          id: nextId(),
          type: 'system',
          content:
            d.subtype === 'spawned'
              ? `New goal: ${d.title ?? d.goal_id} (${d.reason ?? 'spawned'})`
              : `Goal "${d.title ?? d.goal_id}" is now ${d.status ?? 'updated'} (${d.reason ?? ''})`,
          timestamp: Date.now(),
        });
      }
    }

    if (type === 'background' || type === 'identity') {
      addBackgroundEntry(toBackgroundEntry(type, data as Record<string, unknown>));
    }

    if (type === 'chat_ack') {
      // Chat ack handled separately
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const sendMessage = useCallback((content: string) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'chat', content, role: 'user' }));
      addChatMessage({
        id: nextId(),
        role: 'user',
        content,
        timestamp: Date.now(),
      });
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    connect();
    return () => {
      // Clean up on unmount — prevents double-subscription in StrictMode
      connectingRef.current = false;
      if (wsRef.current) {
        wsRef.current.onclose = null;  // Prevent reconnect on intentional close
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [connect]);

  return { sendMessage };
}
