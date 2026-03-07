/** Activity Log — chronological feed of actions and decisions. */

import { motion, AnimatePresence } from 'framer-motion';
import { useEntityStore } from '../../stores/entityStore';
import { Panel } from '../shared/Panel';

const ACTION_CONFIG: Record<string, { icon: string; label: string; color: string }> = {
  tool_use: { icon: '🔧', label: 'Tool Use', color: 'text-accent-cyan' },
  message: { icon: '💬', label: 'Message', color: 'text-accent-purple' },
  rest: { icon: '😴', label: 'Rest', color: 'text-accent-blue' },
  wait: { icon: '⏳', label: 'Wait', color: 'text-text-muted' },
};

export function ActivityPanel() {
  const activities = useEntityStore((s) => s.activities);

  return (
    <Panel title="Activity Log" icon="📋">
      <div className="max-h-[400px] overflow-y-auto space-y-2 -mx-4 px-4">
        {activities.length === 0 ? (
          <div className="text-text-muted text-sm text-center py-8">
            <div className="text-2xl mb-2">📋</div>
            No actions taken yet...
          </div>
        ) : (
          <AnimatePresence>
            {activities.map((entry) => {
              const cfg = ACTION_CONFIG[entry.action_type] || ACTION_CONFIG.wait;
              return (
                <motion.div
                  key={entry.id}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  className="bg-bg-secondary border border-border rounded-lg p-3"
                >
                  <div className="flex items-center gap-2 mb-1">
                    <span>{cfg.icon}</span>
                    <span className={`text-xs font-semibold ${cfg.color}`}>{cfg.label}</span>
                    {entry.tool_name && (
                      <span className="text-xs text-text-muted font-mono bg-bg-card px-1.5 py-0.5 rounded">
                        {entry.tool_name}
                      </span>
                    )}
                    <span className="text-[10px] text-text-muted font-mono ml-auto">
                      {new Date(entry.timestamp).toLocaleTimeString()}
                    </span>
                  </div>
                  {entry.reasoning && (
                    <p className="text-xs text-text-secondary mb-1">{entry.reasoning}</p>
                  )}
                  {entry.result && (
                    <p className="text-xs text-text-muted font-mono bg-bg-card rounded px-2 py-1 truncate">
                      {entry.result}
                    </p>
                  )}
                  {entry.drive_satisfied && (
                    <div className="mt-1">
                      <span className="text-[10px] text-accent-green capitalize">
                        ✓ {entry.drive_satisfied}
                      </span>
                    </div>
                  )}
                </motion.div>
              );
            })}
          </AnimatePresence>
        )}
      </div>
    </Panel>
  );
}
