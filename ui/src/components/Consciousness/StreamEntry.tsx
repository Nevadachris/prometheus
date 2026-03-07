/** Single entry in the stream of consciousness. */

import { motion } from 'framer-motion';
import type { StreamEntry as StreamEntryType } from '../../types/entity';

const TYPE_CONFIG: Record<string, { icon: string; color: string }> = {
  thought: { icon: '💭', color: 'text-text-primary' },
  action: { icon: '⚡', color: 'text-accent-amber' },
  search: { icon: '🔍', color: 'text-accent-cyan' },
  message: { icon: '💬', color: 'text-accent-purple' },
  dream: { icon: '🌙', color: 'text-accent-blue' },
  reflection: { icon: '🪞', color: 'text-accent-green' },
  system: { icon: '⚙️', color: 'text-text-muted' },
};

interface StreamEntryProps {
  entry: StreamEntryType;
}

export function StreamEntryComponent({ entry }: StreamEntryProps) {
  const config = TYPE_CONFIG[entry.type] || TYPE_CONFIG.thought;
  const time = new Date(entry.timestamp).toLocaleTimeString();

  return (
    <motion.div
      initial={{ opacity: 0, x: -10 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.2 }}
      className="flex gap-3 py-2 border-b border-border/50 last:border-0"
    >
      <div className="flex-shrink-0 mt-0.5">
        <span className="text-sm">{config.icon}</span>
      </div>
      <div className="flex-1 min-w-0">
        <p className={`text-sm leading-relaxed ${config.color}`}>
          {entry.content}
        </p>
        <div className="flex items-center gap-2 mt-1">
          <span className="text-[10px] text-text-muted font-mono">{time}</span>
          {entry.mood && (
            <span className="text-[10px] text-text-muted px-1.5 py-0.5 bg-bg-secondary rounded">
              {entry.mood}
            </span>
          )}
          {entry.drive && (
            <span className="text-[10px] text-accent-cyan px-1.5 py-0.5 bg-bg-secondary rounded capitalize">
              {entry.drive}
            </span>
          )}
        </div>
      </div>
    </motion.div>
  );
}
