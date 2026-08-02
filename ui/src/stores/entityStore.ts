/** Zustand store for the entity's cognitive state. */

import { create } from 'zustand';
import type {
  ConsciousnessState,
  StreamEntry,
  ChatMessage,
  ActivityEntry,
  DriveMap,
  BackgroundEntry,
  GoalEvent,
} from '../types/entity';

interface EntityStore {
  // Connection
  connected: boolean;
  setConnected: (v: boolean) => void;

  // Consciousness state
  state: ConsciousnessState | null;
  setState: (s: ConsciousnessState) => void;

  // Stream of consciousness
  stream: StreamEntry[];
  addStreamEntry: (entry: StreamEntry) => void;
  maxStreamEntries: number;

  // Chat
  chatMessages: ChatMessage[];
  addChatMessage: (msg: ChatMessage) => void;

  // Activity log
  activities: ActivityEntry[];
  addActivity: (entry: ActivityEntry) => void;
  maxActivities: number;

  // Drive history (for sparklines)
  driveHistory: Record<string, number[]>;
  pushDriveSnapshot: (drives: DriveMap) => void;
  maxHistory: number;

  // Background mind feed (dreams, consolidations, identity mutations)
  backgroundFeed: BackgroundEntry[];
  addBackgroundEntry: (entry: BackgroundEntry) => void;
  maxBackgroundEntries: number;

  // Goal events — the Goals panel refetches when one arrives, so the panel
  // is live without the store having to mirror the goal store itself.
  goalEvents: GoalEvent[];
  addGoalEvent: (event: GoalEvent) => void;
  maxGoalEvents: number;

  // Tick counter for heartbeat
  lastTickTime: number;
  setLastTickTime: (t: number) => void;
}

export const useEntityStore = create<EntityStore>((set) => ({
  // Connection
  connected: false,
  setConnected: (v) => set({ connected: v }),

  // State
  state: null,
  setState: (s) => set({ state: s }),

  // Stream
  stream: [],
  maxStreamEntries: 200,
  addStreamEntry: (entry) =>
    set((prev) => ({
      stream: [entry, ...prev.stream].slice(0, prev.maxStreamEntries),
    })),

  // Chat
  chatMessages: [],
  addChatMessage: (msg) =>
    set((prev) => ({
      chatMessages: [...prev.chatMessages, msg],
    })),

  // Activity
  activities: [],
  maxActivities: 100,
  addActivity: (entry) =>
    set((prev) => ({
      activities: [entry, ...prev.activities].slice(0, prev.maxActivities),
    })),

  // Drive history
  driveHistory: {},
  maxHistory: 60,
  pushDriveSnapshot: (drives) =>
    set((prev) => {
      const history = { ...prev.driveHistory };
      for (const [name, value] of Object.entries(drives)) {
        if (!history[name]) history[name] = [];
        history[name] = [...history[name], value].slice(-prev.maxHistory);
      }
      return { driveHistory: history };
    }),

  // Background mind
  backgroundFeed: [],
  maxBackgroundEntries: 80,
  addBackgroundEntry: (entry) =>
    set((prev) => ({
      backgroundFeed: [entry, ...prev.backgroundFeed].slice(0, prev.maxBackgroundEntries),
    })),

  // Goal events
  goalEvents: [],
  maxGoalEvents: 40,
  addGoalEvent: (event) =>
    set((prev) => ({
      goalEvents: [event, ...prev.goalEvents].slice(0, prev.maxGoalEvents),
    })),

  // Tick
  lastTickTime: 0,
  setLastTickTime: (t) => set({ lastTickTime: t }),
}));
