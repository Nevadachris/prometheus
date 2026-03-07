/** Hook for accessing entity state with derived values. */

import { useEntityStore } from '../stores/entityStore';

export function useEntityState() {
  const state = useEntityStore((s) => s.state);
  const connected = useEntityStore((s) => s.connected);

  const isAlive = connected && state?.is_running;

  const dominantEmotion = state?.emotions
    ? Object.entries(state.emotions)
        .filter(([k]) => !['valence', 'arousal', 'dominance', 'stability', 'momentum'].includes(k))
        .sort(([, a], [, b]) => b - a)[0]
    : null;

  return {
    state,
    connected,
    isAlive,
    dominantEmotion: dominantEmotion ? { name: dominantEmotion[0], value: dominantEmotion[1] } : null,
  };
}
