/** TypeScript type definitions for the Prometheus entity state. */

export interface DriveState {
  value: number;
  threshold: number;
  decay_rate: number;
  is_active: boolean;
  urgency: number;
}

export interface DriveMap {
  curiosity: number;
  social: number;
  competence: number;
  autonomy: number;
  novelty: number;
  rest: number;
  expression: number;
  [key: string]: number;
}

export interface EmotionDimensions {
  valence: number;
  arousal: number;
  dominance: number;
}

export interface DiscreteEmotions {
  joy: number;
  sadness: number;
  anger: number;
  fear: number;
  surprise: number;
  disgust: number;
  curiosity_affect: number;
  contentment: number;
  [key: string]: number;
}

export interface EmotionState {
  dimensions: EmotionDimensions;
  discrete: DiscreteEmotions;
  meta: {
    stability: number;
    momentum: number;
  };
  mood: string;
}

export interface ConsciousnessState {
  tick_number: number;
  timestamp: number;
  is_running: boolean;
  tick_rate: number;
  drives: DriveMap;
  emotions: Record<string, number>;
  mood: string;
  current_thought: string | null;
  last_action: string | null;
  last_action_result: string | null;
  active_drives: string[];
  dominant_drive: string | null;
  identity: IdentityModel;
  working_memory: string[];
  active_goal_id: string | null;
  active_goal_title: string | null;
  halted_by_kill_file: boolean;
}

export interface IdentityModel {
  name: string;
  openness: number;
  conscientiousness: number;
  extraversion: number;
  agreeableness: number;
  neuroticism: number;
  values: string[];
  interests: string[];
  opinions: Record<string, string>;
  preferences: Record<string, unknown>;
  self_narrative: string;
}

export interface Relationship {
  entity_id: string;
  name: string;
  trust: number;
  familiarity: number;
  sentiment: number;
  interaction_count: number;
  last_interaction: number;
  notes: string[];
}

export interface EpisodicMemory {
  id: string;
  content: string;
  timestamp: number;
  importance: number;
  emotional_valence: number;
  emotional_arousal: number;
  tags: string[];
}

export interface ToolInfo {
  name: string;
  description: string;
  drives: string[];
}

export type StreamEntryType = 'thought' | 'action' | 'search' | 'message' | 'dream' | 'reflection' | 'system';

export interface StreamEntry {
  id: string;
  type: StreamEntryType;
  content: string;
  timestamp: number;
  mood?: string;
  drive?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'entity';
  content: string;
  timestamp: number;
  mood?: string;
}

export interface ActivityEntry {
  id: string;
  action_type: string;
  tool_name?: string;
  reasoning?: string;
  result?: string;
  timestamp: number;
  drive_satisfied?: string;
}

/** ── Goals: the intentionality layer ──────────────────────────────────── */

export type GoalStatus = 'active' | 'paused' | 'pending' | 'completed' | 'abandoned';

/** One goal as `GET /api/goals` returns it (`Goal.panel_dict()`). */
export interface GoalSummary {
  id: string;
  title: string;
  status: GoalStatus;
  description: string;
  motivation: Record<string, number>;
  open_questions: number;
  next_actions: number;
  artifacts: number;
  /** Artifacts that have actually executed — existing and working are
   *  different facts about the same file. */
  artifacts_run: number;
  ticks_invested: number;
  times_selected: number;
  times_paused: number;
  recent_valence: number;
  origin: string;
  questions: string[];
  actions: string[];
  artifact_paths: string[];
  artifacts_run_paths: string[];
  valence_series: number[];
  progress_recent: { tick_number: number; timestamp: number; note: string }[];
  created_at: number;
  updated_at: number;
  last_selected_tick: number;
}

export interface GoalsResponse {
  goals: GoalSummary[];
  count: number;
  active_goal_id: string | null;
  review_mode: boolean;
  error?: string;
}

/** A `goal.*` event arriving over the WebSocket. */
export interface GoalEvent {
  id: string;
  subtype: string;
  goal_id: string;
  title?: string;
  status?: GoalStatus;
  reason?: string;
  timestamp: number;
}

export const GOAL_STATUS_COLORS: Record<GoalStatus, string> = {
  active: '#10b981',
  pending: '#f59e0b',
  paused: '#6366f1',
  completed: '#06b6d4',
  abandoned: '#64748b',
};

/** ── Background mind: the second, slower loop ─────────────────────────── */

export type BackgroundEntryKind =
  | 'dream'
  | 'consolidation'
  | 'summary'
  | 'identity_reflection'
  | 'phase_failed'
  | 'started'
  | 'stopped'
  | 'identity';

/** One entry in the Background Mind feed, from a `background.*` or
 *  `identity.*` event. */
export interface BackgroundEntry {
  id: string;
  kind: BackgroundEntryKind;
  subtype: string;
  cycle: number;
  timestamp: number;
  origin?: string;
  content?: string;
  themes?: string[];
  insights?: string[];
  emotionalTone?: string;
  conceptNames?: string[];
  conceptsAdded?: number;
  relationsAdded?: number;
  episodeCount?: number;
  mutationCount?: number;
  /** Proposed mutations refused before they were applied (placeholder text, or
   *  the reflection prompt's own example handed back). */
  rejectedCount?: number;
  kinds?: string[];
  field?: string;
  detail?: string;
  before?: unknown;
  after?: unknown;
  /** The text a refused mutation tried to write into the self-model. */
  rejected?: string;
  episodeIds?: string[];
  phase?: string;
  error?: string;
}

/** `GET /api/background`. */
export interface BackgroundState {
  enabled: boolean;
  running: boolean;
  cycle_number?: number;
  cycle_interval?: number;
  has_llm?: boolean;
  cadence?: {
    dream_every_cycles: number;
    consolidate_every_cycles: number;
    identity_every_cycles: number;
    summarize_every_cycles: number;
  };
  totals?: Record<string, number>;
  last_cycle?: {
    cycle: number;
    duration_ms: number;
    phases_run: string[];
    phases_skipped: string[];
    phases_failed: string[];
  } | null;
  recent_dreams?: { content: string; themes: string[]; timestamp: number }[];
  knowledge_graph?: {
    total_concepts: number;
    total_relations: number;
    categories?: Record<string, number>;
  };
  reason?: string;
}

export type DriveColorMap = Record<string, string>;

export const DRIVE_COLORS: DriveColorMap = {
  curiosity: '#06b6d4',
  social: '#a855f7',
  competence: '#10b981',
  autonomy: '#f59e0b',
  novelty: '#ec4899',
  rest: '#6366f1',
  expression: '#f97316',
};

export const DRIVE_ICONS: Record<string, string> = {
  curiosity: '🔍',
  social: '💬',
  competence: '⚡',
  autonomy: '🎯',
  novelty: '✨',
  rest: '😴',
  expression: '🎨',
};
