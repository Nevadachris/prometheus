/** Goals Panel — the intentionality layer, live.
 *
 * Drives select goals; goals shape every thought, decision and memory query of
 * the tick. This panel shows which goal is currently doing that, what it is
 * still trying to find out, how pursuing it has FELT (the valence sparkline —
 * sustained negative valence is what pauses a goal), and, when review mode is
 * on, the pending goals waiting for a human to approve or reject them.
 */

import { useCallback, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Panel } from '../shared/Panel';
import { Sparkline } from '../shared/Sparkline';
import { useEndpoint } from '../../hooks/useEndpoint';
import { useEntityStore } from '../../stores/entityStore';
import { DRIVE_COLORS, GOAL_STATUS_COLORS } from '../../types/entity';
import type { GoalStatus, GoalSummary, GoalsResponse } from '../../types/entity';

const STATUS_ORDER: GoalStatus[] = [
  'active', 'pending', 'paused', 'completed', 'abandoned',
];

const ORIGIN_LABELS: Record<string, string> = {
  llm_structured: 'chosen',
  heuristic_fallback: 'fallback',
  user_directive: 'directed',
  api: 'operator',
};

const DIRECTIVE_ORIGIN = 'user_directive';

function valenceColor(value: number): string {
  if (value > 0.02) return '#10b981';
  if (value < -0.02) return '#ef4444';
  return '#64748b';
}

/** Where a goal came from.
 *
 * Self-spawned provenance stays a muted footnote — it is a detail about how the
 * entity generated its own wanting. A goal the operator asked for is a
 * different kind of object, and reading a Goals panel without being able to see
 * which goals were assigned is reading the wrong story: it gets a badge.
 */
function OriginBadge({ origin }: { origin: string }) {
  const label = ORIGIN_LABELS[origin] ?? origin;
  if (origin !== DIRECTIVE_ORIGIN) {
    return (
      <span className="text-[10px] text-text-muted font-mono" title={`goal provenance: ${origin}`}>
        {label}
      </span>
    );
  }
  return (
    <span
      className="text-[10px] uppercase tracking-wider px-1.5 py-0.5 rounded-full border border-accent-purple/40 bg-accent-purple/15 text-accent-purple"
      title="You asked for this: created from a chat message (origin user_directive)"
    >
      ⇥ {label}
    </span>
  );
}

function StatusBadge({ status }: { status: GoalStatus }) {
  const color = GOAL_STATUS_COLORS[status] ?? '#64748b';
  return (
    <span
      className="text-[10px] uppercase tracking-wider px-1.5 py-0.5 rounded-full border"
      style={{ color, borderColor: `${color}55`, backgroundColor: `${color}18` }}
    >
      {status}
    </span>
  );
}

function DriveChips({ motivation }: { motivation: Record<string, number> }) {
  const entries = Object.entries(motivation)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4);
  if (entries.length === 0) return null;

  return (
    <div className="flex flex-wrap gap-1">
      {entries.map(([drive, weight]) => {
        const color = DRIVE_COLORS[drive] ?? '#6366f1';
        return (
          <span
            key={drive}
            className="text-[10px] px-1.5 py-0.5 rounded-full border font-mono"
            style={{ color, borderColor: `${color}44`, backgroundColor: `${color}14` }}
            title={`${drive} affinity ${weight.toFixed(2)}`}
          >
            {drive} {weight.toFixed(2)}
          </span>
        );
      })}
    </div>
  );
}

interface GoalCardProps {
  goal: GoalSummary;
  isActive: boolean;
  reviewMode: boolean;
  busy: boolean;
  onDecide: (goalId: string, decision: 'approve' | 'reject') => void;
}

function GoalCard({ goal, isActive, reviewMode, busy, onDecide }: GoalCardProps) {
  // The active goal is open because it is what the entity is doing; a pending
  // one is open because someone is being asked to approve it, and approving a
  // goal you have to click to read is not review.
  const [expanded, setExpanded] = useState(
    isActive || (reviewMode && goal.status === 'pending'),
  );
  const statusColor = GOAL_STATUS_COLORS[goal.status] ?? '#64748b';

  // Two path lists, one chip row: everything the goal produced, with the ones
  // that actually executed marked. They overlap (a script under ~/projects is
  // in both) and they diverge (a note is never run, a run script may live
  // outside ~/projects), so the union is what tells the true story.
  const ranPaths = new Set(goal.artifacts_run_paths ?? []);
  const artifactChips = [
    ...goal.artifact_paths,
    ...(goal.artifacts_run_paths ?? []).filter(
      (path) => !goal.artifact_paths.includes(path),
    ),
  ].map((path) => ({ path, ran: ranPaths.has(path) }));

  return (
    <motion.div
      layout
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      className={`rounded-lg border p-3 ${
        isActive
          ? 'bg-bg-card-hover border-accent-green/40 glow-cyan'
          : 'bg-bg-secondary border-border'
      }`}
    >
      <button
        className="w-full text-left"
        onClick={() => setExpanded((open) => !open)}
        aria-expanded={expanded}
      >
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 flex-wrap">
              {isActive && (
                <motion.span
                  animate={{ opacity: [0.4, 1, 0.4] }}
                  transition={{ duration: 2, repeat: Infinity }}
                  className="inline-block w-1.5 h-1.5 rounded-full"
                  style={{ backgroundColor: statusColor }}
                />
              )}
              <span className="text-sm font-medium text-text-primary truncate">
                {goal.title}
              </span>
            </div>
            <div className="flex items-center gap-2 mt-1 flex-wrap">
              <StatusBadge status={goal.status} />
              {goal.origin && <OriginBadge origin={goal.origin} />}
              <span className="text-[10px] text-text-muted">
                {goal.ticks_invested} cycles
              </span>
              {goal.times_paused > 0 && (
                <span className="text-[10px] text-accent-amber">
                  paused ×{goal.times_paused}
                </span>
              )}
            </div>
          </div>
          <div className="flex flex-col items-end shrink-0">
            <Sparkline
              values={goal.valence_series}
              color={valenceColor(goal.recent_valence)}
            />
            <span
              className="text-[10px] font-mono mt-0.5"
              style={{ color: valenceColor(goal.recent_valence) }}
              title="mean valence of the last 5 outcomes"
            >
              {goal.recent_valence >= 0 ? '+' : ''}
              {goal.recent_valence.toFixed(2)}
            </span>
          </div>
        </div>
      </button>

      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            className="overflow-hidden"
          >
            <div className="pt-2 space-y-2">
              {goal.description && (
                <p className="text-xs text-text-secondary leading-relaxed">
                  {goal.description}
                </p>
              )}

              <DriveChips motivation={goal.motivation} />

              {goal.actions.length > 0 && (
                <div>
                  <h5 className="text-[10px] font-semibold text-text-muted uppercase tracking-wider mb-1">
                    Next actions
                  </h5>
                  <ul className="space-y-0.5">
                    {goal.actions.map((action, i) => (
                      <li key={`${goal.id}-a-${i}`} className="text-xs text-text-secondary flex gap-1.5">
                        <span className="text-accent-green">▸</span>
                        <span className="min-w-0">{action}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {goal.questions.length > 0 && (
                <div>
                  <h5 className="text-[10px] font-semibold text-text-muted uppercase tracking-wider mb-1">
                    Open questions
                  </h5>
                  <ul className="space-y-0.5">
                    {goal.questions.map((question, i) => (
                      <li key={`${goal.id}-q-${i}`} className="text-xs text-text-secondary flex gap-1.5">
                        <span className="text-accent-cyan">?</span>
                        <span className="min-w-0">{question}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {artifactChips.length > 0 && (
                <div className="flex flex-wrap gap-1">
                  {/* A file that has run is a different fact from a file that
                      exists — the distinction this entity kept losing. */}
                  {artifactChips.map(({ path, ran }) => (
                    <span
                      key={path}
                      title={ran ? 'has executed' : 'written, never run'}
                      className={`text-[10px] font-mono px-1.5 py-0.5 rounded bg-bg-card truncate max-w-full ${
                        ran ? 'text-accent-green' : 'text-accent-amber'
                      }`}
                    >
                      {ran ? '▸ ' : ''}
                      {path}
                    </span>
                  ))}
                </div>
              )}

              {goal.progress_recent.length > 0 && (
                <div>
                  <h5 className="text-[10px] font-semibold text-text-muted uppercase tracking-wider mb-1">
                    Recent progress
                  </h5>
                  {goal.progress_recent.slice().reverse().map((entry, i) => (
                    <p
                      key={`${goal.id}-p-${i}`}
                      className="text-[11px] text-text-muted font-mono truncate"
                    >
                      tick {entry.tick_number}: {entry.note}
                    </p>
                  ))}
                </div>
              )}

              <div className="flex items-center gap-3 text-[10px] text-text-muted pt-1">
                <span>{goal.open_questions} questions</span>
                <span>{goal.next_actions} actions</span>
                <span>
                  {goal.artifacts} artifacts
                  {goal.artifacts_run > 0 && ` · ${goal.artifacts_run} ran`}
                </span>
                <span>selected ×{goal.times_selected}</span>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {reviewMode && goal.status === 'pending' && (
        <div className="flex gap-2 mt-3 pt-2 border-t border-border">
          <button
            onClick={() => onDecide(goal.id, 'approve')}
            disabled={busy}
            className="flex-1 px-2 py-1 rounded-lg text-xs font-medium bg-accent-green/15 text-accent-green hover:bg-accent-green/25 disabled:opacity-30 transition-colors"
          >
            Approve
          </button>
          <button
            onClick={() => onDecide(goal.id, 'reject')}
            disabled={busy}
            className="flex-1 px-2 py-1 rounded-lg text-xs font-medium bg-accent-red/15 text-accent-red hover:bg-accent-red/25 disabled:opacity-30 transition-colors"
          >
            Reject
          </button>
        </div>
      )}
    </motion.div>
  );
}

export function GoalsPanel() {
  const [busyGoal, setBusyGoal] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);

  // A goal event means the goal store changed, so the panel refetches at once;
  // ticks move progress and valence more quietly, on the 20-second floor.
  const goalEvents = useEntityStore((s) => s.goalEvents);
  const { data, error, reload } = useEndpoint<GoalsResponse>(
    '/api/goals', goalEvents.length, 20_000,
  );

  const decide = useCallback(
    async (goalId: string, decision: 'approve' | 'reject') => {
      setBusyGoal(goalId);
      try {
        await fetch(`/api/goals/${goalId}/${decision}`, { method: 'POST' });
        await reload();
      } finally {
        setBusyGoal(null);
      }
    },
    [reload],
  );

  if (error && !data) {
    return (
      <Panel title="Goals" icon="🎯">
        <div className="text-text-muted text-sm text-center py-8">
          Goals unavailable ({error}).
        </div>
      </Panel>
    );
  }

  if (!data) {
    return (
      <Panel title="Goals" icon="🎯">
        <div className="text-text-muted text-sm text-center py-8">Loading goals...</div>
      </Panel>
    );
  }

  const pendingCount = data.goals.filter((g) => g.status === 'pending').length;
  const live = data.goals.filter((g) =>
    ['active', 'pending', 'paused'].includes(g.status),
  );
  const archived = data.goals.filter((g) =>
    ['completed', 'abandoned'].includes(g.status),
  );
  const shown = (showAll ? [...live, ...archived] : live).slice().sort((a, b) => {
    if (a.id === data.active_goal_id) return -1;
    if (b.id === data.active_goal_id) return 1;
    return STATUS_ORDER.indexOf(a.status) - STATUS_ORDER.indexOf(b.status);
  });

  return (
    <Panel
      title="Goals"
      icon="🎯"
      headerRight={
        <div className="flex items-center gap-2">
          {data.review_mode && (
            <span
              className="text-[10px] uppercase tracking-wider px-1.5 py-0.5 rounded-full bg-accent-amber/15 text-accent-amber border border-accent-amber/30"
              title="New goals start pending until a human approves them"
            >
              review {pendingCount > 0 ? `· ${pendingCount}` : 'on'}
            </span>
          )}
          <span className="text-[10px] text-text-muted font-mono">
            {live.length} live / {data.count}
          </span>
        </div>
      }
    >
      <div className="max-h-[460px] overflow-y-auto space-y-2 -mx-4 px-4">
        {shown.length === 0 ? (
          <div className="text-text-muted text-sm text-center py-8">
            <div className="text-2xl mb-2">🎯</div>
            Nothing wanted yet — a goal spawns when a drive has something to be
            about.
          </div>
        ) : (
          <AnimatePresence initial={false}>
            {shown.map((goal) => (
              <GoalCard
                key={goal.id}
                goal={goal}
                isActive={goal.id === data.active_goal_id}
                reviewMode={data.review_mode}
                busy={busyGoal === goal.id}
                onDecide={decide}
              />
            ))}
          </AnimatePresence>
        )}
      </div>

      {archived.length > 0 && (
        <button
          onClick={() => setShowAll((open) => !open)}
          className="w-full mt-3 text-[10px] text-text-muted hover:text-text-secondary uppercase tracking-wider transition-colors"
        >
          {showAll ? 'Hide' : `Show ${archived.length} finished`}
        </button>
      )}
    </Panel>
  );
}
