/** Consciousness loop heartbeat indicator with tick rate display. */

import { motion } from 'framer-motion';
import { useEffect, useState } from 'react';

interface HeartbeatProps {
  tickRate: number;
  isRunning: boolean;
  tickNumber: number;
}

export function Heartbeat({ tickRate, isRunning, tickNumber }: HeartbeatProps) {
  const [pulse, setPulse] = useState(false);

  useEffect(() => {
    setPulse(true);
    const t = setTimeout(() => setPulse(false), 300);
    return () => clearTimeout(t);
  }, [tickNumber]);

  return (
    <div className="flex items-center gap-3">
      <div className="relative">
        <motion.div
          className={`w-4 h-4 rounded-full ${isRunning ? 'bg-accent-cyan' : 'bg-text-muted'}`}
          animate={pulse ? { scale: [1, 1.5, 1], opacity: [0.6, 1, 0.6] } : {}}
          transition={{ duration: 0.3 }}
        />
        {isRunning && (
          <motion.div
            className="absolute inset-0 rounded-full bg-accent-cyan"
            animate={{ scale: [1, 2.5], opacity: [0.4, 0] }}
            transition={{ duration: 1, repeat: Infinity }}
          />
        )}
      </div>
      <div className="text-xs">
        <div className="font-mono text-text-primary">
          Tick #{tickNumber}
        </div>
        <div className="text-text-muted">
          {isRunning ? `${tickRate.toFixed(1)}s interval` : 'Stopped'}
        </div>
      </div>
    </div>
  );
}
