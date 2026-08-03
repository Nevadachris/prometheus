/** Background Mind — the second, slower loop, streaming live.
 *
 * The foreground loop is attention. This is what runs underneath it: dreams
 * composed from recent episodes, experience distilled into the knowledge graph,
 * the self-model revised, old memory compressed. It runs on its own task and
 * its own endpoint, so without a feed its work is only visible in the JSONL log
 * after the fact.
 *
 * Identity mutations are shown with the episodes that motivated them — an
 * identity change without its evidence is exactly the unauditable
 * self-revision the architecture forbids.
 */

import { motion, AnimatePresence } from 'framer-motion';
import { Panel } from '../shared/Panel';
import { useEndpoint } from '../../hooks/useEndpoint';
import { useEntityStore } from '../../stores/entityStore';
import type { BackgroundEntry, BackgroundState } from '../../types/entity';

const ENTRY_STYLE: Record<string, { icon: string; label: string; color: string }> = {
  dream: { icon: '🌙', label: 'Dream', color: '#a855f7' },
  consolidation: { icon: '🕸️', label: 'Consolidation', color: '#06b6d4' },
  summary: { icon: '🗜️', label: 'Summary', color: '#3b82f6' },
  identity_reflection: { icon: '🪞', label: 'Reflection', color: '#f59e0b' },
  identity: { icon: '🪪', label: 'Identity', color: '#f59e0b' },
  phase_failed: { icon: '⚠️', label: 'Phase failed', color: '#ef4444' },
  started: { icon: '⏻', label: 'Started', color: '#10b981' },
  stopped: { icon: '⏹', label: 'Stopped', color: '#64748b' },
};

const IDENTITY_LABELS: Record<string, string> = {
  interest_added: 'new interest',
  value_added: 'new value',
  narrative_updated: 'self-narrative rewritten',
  trait_drifted: 'trait drifted',
  interaction_recorded: 'relationship updated',
  mutation_rejected: 'mutation refused',
};

function asText(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'string') return value;
  if (typeof value === 'number') return value.toFixed(3);
  if (Array.isArray(value)) return value.map(asText).join(', ');
  return JSON.stringify(value);
}

function FeedEntry({ entry }: { entry: BackgroundEntry }) {
  const style = ENTRY_STYLE[entry.kind] ?? ENTRY_STYLE.dream;
  const label =
    entry.kind === 'identity'
      ? IDENTITY_LABELS[entry.subtype] ?? entry.subtype.replace(/_/g, ' ')
      : style.label;

  return (
    <motion.div
      initial={{ opacity: 0, x: -8 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0 }}
      className="bg-bg-secondary border border-border rounded-lg p-3"
    >
      <div className="flex items-center gap-2 mb-1 flex-wrap">
        <span>{style.icon}</span>
        <span className="text-xs font-semibold" style={{ color: style.color }}>
          {label}
        </span>
        {entry.origin && entry.kind !== 'identity' && (
          <span
            className="text-[10px] text-text-muted font-mono bg-bg-card px-1.5 py-0.5 rounded"
            title="how this output was produced"
          >
            {entry.origin}
          </span>
        )}
        <span className="text-[10px] text-text-muted font-mono ml-auto">
          {entry.cycle > 0 && `cycle ${entry.cycle} · `}
          {new Date(entry.timestamp).toLocaleTimeString()}
        </span>
      </div>

      {entry.kind === 'dream' && (
        <>
          {entry.content && (
            <p className="text-xs text-text-secondary leading-relaxed italic">
              "{entry.content}"
            </p>
          )}
          {(entry.themes?.length ?? 0) > 0 && (
            <div className="flex flex-wrap gap-1 mt-1.5">
              {entry.themes!.map((theme) => (
                <span
                  key={theme}
                  className="text-[10px] px-1.5 py-0.5 rounded-full bg-accent-purple/10 text-accent-purple border border-accent-purple/20"
                >
                  {theme}
                </span>
              ))}
            </div>
          )}
          {entry.emotionalTone && (
            <p className="text-[10px] text-text-muted mt-1">felt: {entry.emotionalTone}</p>
          )}
        </>
      )}

      {entry.kind === 'consolidation' && (
        <>
          <p className="text-xs text-text-secondary">
            +{entry.conceptsAdded ?? 0} concepts, +{entry.relationsAdded ?? 0} relations
            {entry.episodeCount ? ` from ${entry.episodeCount} episodes` : ''}
          </p>
          {(entry.conceptNames?.length ?? 0) > 0 && (
            <div className="flex flex-wrap gap-1 mt-1.5">
              {entry.conceptNames!.map((name) => (
                <span
                  key={name}
                  className="text-[10px] px-1.5 py-0.5 rounded-full bg-accent-cyan/10 text-accent-cyan border border-accent-cyan/20"
                >
                  {name}
                </span>
              ))}
            </div>
          )}
        </>
      )}

      {entry.kind === 'summary' && (
        <>
          <p className="text-xs text-text-secondary leading-relaxed">{entry.content}</p>
          <p className="text-[10px] text-text-muted mt-1">
            {entry.episodeCount ?? 0} episodes compressed
          </p>
        </>
      )}

      {entry.kind === 'identity_reflection' && (
        <p className="text-xs text-text-secondary">
          {entry.mutationCount ?? 0} mutation{entry.mutationCount === 1 ? '' : 's'}
          {(entry.kinds?.length ?? 0) > 0 && `: ${entry.kinds!.join(', ').replace(/_/g, ' ')}`}
          {(entry.rejectedCount ?? 0) > 0 && (
            <span className="text-accent-red"> · {entry.rejectedCount} refused</span>
          )}
        </p>
      )}

      {entry.kind === 'identity' && (
        <>
          <p className="text-xs text-text-secondary">
            <span
              className={
                entry.subtype === 'mutation_rejected'
                  ? 'text-accent-red font-medium'
                  : 'text-accent-amber font-medium'
              }
            >
              {entry.field}
            </span>
            {entry.detail ? ` — ${entry.detail}` : ''}
          </p>
          {entry.subtype === 'mutation_rejected' && entry.rejected && (
            <p
              className="text-[10px] text-text-muted font-mono mt-0.5 line-through"
              title="text refused before it could enter the self-model"
            >
              {entry.rejected}
            </p>
          )}
          {entry.subtype === 'trait_drifted' && (
            <p className="text-[10px] text-text-muted font-mono mt-0.5">
              {asText(entry.before)} → {asText(entry.after)}
            </p>
          )}
          {/* A rewrite of the entity's own story about itself, shown with what
              it replaced — the before/after Hard Constraint 5 requires, which
              this feed previously rendered as an empty detail line. */}
          {entry.subtype === 'narrative_updated' && (
            <p className="text-[10px] text-text-muted mt-0.5 italic">
              was: "{asText(entry.before).slice(0, 160)}"
            </p>
          )}
          {(entry.episodeIds?.length ?? 0) > 0 && (
            <p
              className="text-[10px] text-text-muted font-mono mt-1 truncate"
              title="the episodes that motivated this change"
            >
              from {entry.episodeIds!.join(', ')}
            </p>
          )}
        </>
      )}

      {entry.kind === 'phase_failed' && (
        <p className="text-xs text-accent-red font-mono truncate" title={entry.error}>
          {entry.phase}: {entry.error}
        </p>
      )}
    </motion.div>
  );
}

export function BackgroundPanel() {
  const feed = useEntityStore((s) => s.backgroundFeed);
  // Every feed entry means the background mind just did something, so the
  // totals it reports have moved; its own cadence is minutes, so 30s is a
  // generous floor between polls.
  const { data: summary } = useEndpoint<BackgroundState>(
    '/api/background', feed.length, 30_000,
  );

  const totals = summary?.totals ?? {};
  const running = Boolean(summary?.running);
  const enabled = summary?.enabled ?? false;

  return (
    <Panel
      title="Background Mind"
      icon="🌙"
      headerRight={
        <span className="flex items-center gap-1.5">
          <span
            className={`inline-block w-1.5 h-1.5 rounded-full ${
              running ? 'bg-accent-green animate-heartbeat' : 'bg-text-muted'
            }`}
          />
          <span className="text-[10px] text-text-muted font-mono">
            {enabled ? (running ? `cycle ${summary?.cycle_number ?? 0}` : 'idle') : 'disabled'}
          </span>
        </span>
      }
    >
      <div className="space-y-3">
        {/* Totals — what this mind has produced so far */}
        <div className="grid grid-cols-4 gap-2">
          {[
            { label: 'dreams', value: totals.dreams ?? 0, color: '#a855f7' },
            {
              label: 'concepts',
              value: summary?.knowledge_graph?.total_concepts ?? 0,
              color: '#06b6d4',
            },
            { label: 'identity', value: totals.identity_mutations ?? 0, color: '#f59e0b' },
            { label: 'summaries', value: totals.summaries ?? 0, color: '#3b82f6' },
          ].map((stat) => (
            <div
              key={stat.label}
              className="bg-bg-secondary border border-border rounded-lg px-2 py-1.5 text-center"
            >
              <div className="text-sm font-semibold font-mono" style={{ color: stat.color }}>
                {stat.value}
              </div>
              <div className="text-[10px] text-text-muted">{stat.label}</div>
            </div>
          ))}
        </div>

        {summary?.cadence && (
          <p className="text-[10px] text-text-muted font-mono">
            every {Math.round(summary.cycle_interval ?? 0)}s · dream ×
            {summary.cadence.dream_every_cycles} · consolidate ×
            {summary.cadence.consolidate_every_cycles} · identity ×
            {summary.cadence.identity_every_cycles} · summarize ×
            {summary.cadence.summarize_every_cycles}
          </p>
        )}

        {/* Live feed */}
        <div className="max-h-[380px] overflow-y-auto space-y-2 -mx-4 px-4">
          {feed.length === 0 ? (
            <div className="text-text-muted text-sm text-center py-8">
              <div className="text-2xl mb-2">🌙</div>
              {enabled
                ? 'Nothing dreamt yet — the background mind runs on its own cadence.'
                : 'The background mind is disabled in config.'}
            </div>
          ) : (
            <AnimatePresence initial={false}>
              {feed.map((entry) => (
                <FeedEntry key={entry.id} entry={entry} />
              ))}
            </AnimatePresence>
          )}
        </div>
      </div>
    </Panel>
  );
}
