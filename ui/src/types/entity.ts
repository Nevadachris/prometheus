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
