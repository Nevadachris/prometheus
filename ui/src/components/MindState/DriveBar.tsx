/** Animated drive level bar with threshold marker. */

import { motion } from 'framer-motion';
import { DRIVE_COLORS, DRIVE_ICONS } from '../../types/entity';

interface DriveBarProps {
  name: string;
  value: number;
  threshold?: number;
  isActive?: boolean;
}

export function DriveBar({ name, value, threshold = 0.7, isActive }: DriveBarProps) {
  const color = DRIVE_COLORS[name] || '#6366f1';
  const icon = DRIVE_ICONS[name] || '●';
  const pct = Math.round(value * 100);

  return (
    <div className="group">
      <div className="flex items-center justify-between mb-1">
        <span className="text-xs font-medium text-text-secondary capitalize flex items-center gap-1.5">
          <span>{icon}</span>
          {name}
          {isActive && (
            <motion.span
              initial={{ scale: 0 }}
              animate={{ scale: 1 }}
              className="inline-block w-1.5 h-1.5 rounded-full bg-accent-amber"
            />
          )}
        </span>
        <span className="text-xs font-mono text-text-muted">{pct}%</span>
      </div>
      <div className="relative h-2 bg-bg-secondary rounded-full overflow-hidden">
        <motion.div
          className="absolute inset-y-0 left-0 rounded-full"
          style={{ backgroundColor: color }}
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.5, ease: 'easeOut' }}
        />
        {/* Threshold marker */}
        <div
          className="absolute top-0 bottom-0 w-0.5 bg-text-muted opacity-50"
          style={{ left: `${threshold * 100}%` }}
        />
      </div>
    </div>
  );
}
