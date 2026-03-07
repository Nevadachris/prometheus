/** Animated connection status indicator. */

import { motion } from 'framer-motion';

interface StatusDotProps {
  connected: boolean;
  label?: string;
}

export function StatusDot({ connected, label }: StatusDotProps) {
  return (
    <div className="flex items-center gap-2">
      <motion.div
        className={`w-2.5 h-2.5 rounded-full ${connected ? 'bg-accent-green' : 'bg-accent-red'}`}
        animate={connected ? { scale: [1, 1.3, 1] } : {}}
        transition={{ duration: 2, repeat: Infinity }}
      />
      {label && (
        <span className="text-xs text-text-muted">{label}</span>
      )}
    </div>
  );
}
