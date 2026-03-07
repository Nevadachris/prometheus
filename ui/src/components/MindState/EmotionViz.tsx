/** Emotional state visualization — PAD dimensions + discrete emotions. */

import { motion } from 'framer-motion';

interface EmotionVizProps {
  emotions: Record<string, number>;
  mood: string;
}

const PAD_KEYS = ['valence', 'arousal', 'dominance'];
const DISCRETE_KEYS = ['joy', 'sadness', 'anger', 'fear', 'surprise', 'disgust', 'curiosity_affect', 'contentment'];

const EMOTION_COLORS: Record<string, string> = {
  joy: '#fbbf24',
  sadness: '#60a5fa',
  anger: '#ef4444',
  fear: '#a78bfa',
  surprise: '#f472b6',
  disgust: '#84cc16',
  curiosity_affect: '#06b6d4',
  contentment: '#34d399',
};

const EMOTION_LABELS: Record<string, string> = {
  curiosity_affect: 'curiosity',
};

export function EmotionViz({ emotions, mood }: EmotionVizProps) {
  const valence = emotions.valence ?? 0;
  const arousal = emotions.arousal ?? 0;
  const dominance = emotions.dominance ?? 0;

  // Map valence/arousal to x/y position in a small 2D space
  const dotX = ((valence + 1) / 2) * 100;
  const dotY = (1 - arousal) * 100;

  return (
    <div className="space-y-4">
      {/* Mood summary */}
      <div className="text-center">
        <span className="text-lg font-medium capitalize" style={{
          color: valence > 0.2 ? '#34d399' : valence < -0.2 ? '#60a5fa' : '#94a3b8'
        }}>
          {mood || 'neutral'}
        </span>
      </div>

      {/* PAD Space — 2D plot */}
      <div className="relative w-full h-24 bg-bg-secondary rounded-lg border border-border overflow-hidden">
        <div className="absolute inset-0 flex items-center justify-center">
          <div className="w-px h-full bg-border" />
        </div>
        <div className="absolute inset-0 flex items-center">
          <div className="w-full h-px bg-border" />
        </div>
        <motion.div
          className="absolute w-3 h-3 rounded-full bg-accent-cyan"
          style={{ filter: 'blur(0.5px)', boxShadow: '0 0 8px rgba(6, 182, 212, 0.6)' }}
          animate={{ left: `${dotX}%`, top: `${dotY}%` }}
          transition={{ duration: 0.8, ease: 'easeOut' }}
        />
        <div className="absolute bottom-0.5 left-1 text-[9px] text-text-muted">-V</div>
        <div className="absolute bottom-0.5 right-1 text-[9px] text-text-muted">+V</div>
        <div className="absolute top-0.5 left-1 text-[9px] text-text-muted">+A</div>
      </div>

      {/* PAD values */}
      <div className="flex justify-between text-xs text-text-muted font-mono">
        <span>V: {valence.toFixed(2)}</span>
        <span>A: {arousal.toFixed(2)}</span>
        <span>D: {dominance.toFixed(2)}</span>
      </div>

      {/* Discrete emotions */}
      <div className="grid grid-cols-2 gap-1.5">
        {DISCRETE_KEYS.map((key) => {
          const v = emotions[key] ?? 0;
          const color = EMOTION_COLORS[key] || '#6366f1';
          const label = EMOTION_LABELS[key] || key;
          return (
            <div key={key} className="flex items-center gap-2">
              <span className="text-[10px] text-text-muted w-16 truncate capitalize">{label}</span>
              <div className="flex-1 h-1.5 bg-bg-secondary rounded-full overflow-hidden">
                <motion.div
                  className="h-full rounded-full"
                  style={{ backgroundColor: color }}
                  animate={{ width: `${v * 100}%` }}
                  transition={{ duration: 0.5 }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
