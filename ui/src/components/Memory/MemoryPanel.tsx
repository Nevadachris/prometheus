/** Memory Explorer — browse episodic memories with search. */

import { useState, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Panel } from '../shared/Panel';
import type { EpisodicMemory } from '../../types/entity';

export function MemoryPanel() {
  const [memories, setMemories] = useState<EpisodicMemory[]>([]);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);

  const search = useCallback(async () => {
    setLoading(true);
    setHasSearched(true);
    try {
      const params = new URLSearchParams({ limit: '20' });
      if (query) params.set('query', query);
      const res = await fetch(`/api/memories?${params}`);
      const data = await res.json();
      setMemories(
        (data.memories || []).map((m: Record<string, unknown>, i: number) => ({
          id: (m.id as string) || `mem-${i}`,
          content: (m.content as string) || (m.document as string) || '',
          timestamp: (m.timestamp as number) || Date.now() / 1000,
          importance: (m.importance as number) || 0,
          emotional_valence: (m.emotional_valence as number) || 0,
          emotional_arousal: (m.emotional_arousal as number) || 0,
          tags: (m.tags as string[]) || [],
        })),
      );
    } catch {
      setMemories([]);
    }
    setLoading(false);
  }, [query]);

  const handleKey = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') search();
  };

  return (
    <Panel title="Memory Explorer" icon="🧩">
      <div className="space-y-3">
        {/* Search bar */}
        <div className="flex gap-2">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKey}
            placeholder="Search memories..."
            className="flex-1 bg-bg-secondary border border-border rounded-lg px-3 py-1.5 text-sm text-text-primary placeholder-text-muted focus:outline-none focus:border-accent-purple transition-colors"
          />
          <button
            onClick={search}
            disabled={loading}
            className="px-3 py-1.5 bg-accent-purple/20 text-accent-purple rounded-lg text-sm font-medium hover:bg-accent-purple/30 disabled:opacity-30 transition-colors"
          >
            {loading ? '...' : 'Search'}
          </button>
        </div>

        {/* Results */}
        <div className="max-h-[400px] overflow-y-auto space-y-2">
          <AnimatePresence>
            {memories.map((mem) => (
              <motion.div
                key={mem.id}
                initial={{ opacity: 0, y: 5 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                className="bg-bg-secondary border border-border rounded-lg p-3"
              >
                <p className="text-sm text-text-primary leading-relaxed">{mem.content}</p>
                <div className="flex items-center gap-3 mt-2 text-[10px] text-text-muted">
                  <span className="font-mono">
                    {new Date(mem.timestamp * 1000).toLocaleString()}
                  </span>
                  <span>
                    Importance: {(mem.importance * 100).toFixed(0)}%
                  </span>
                  <span style={{
                    color: mem.emotional_valence > 0 ? '#34d399' : mem.emotional_valence < 0 ? '#60a5fa' : '#94a3b8'
                  }}>
                    Valence: {mem.emotional_valence.toFixed(2)}
                  </span>
                  {mem.tags.length > 0 && (
                    <div className="flex gap-1">
                      {mem.tags.map((tag) => (
                        <span key={tag} className="px-1.5 py-0.5 bg-bg-card rounded text-accent-cyan">
                          {tag}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </motion.div>
            ))}
          </AnimatePresence>

          {hasSearched && memories.length === 0 && !loading && (
            <div className="text-text-muted text-sm text-center py-8">
              No memories found.
            </div>
          )}

          {!hasSearched && (
            <div className="text-text-muted text-sm text-center py-8">
              <div className="text-2xl mb-2">🧩</div>
              Search through the entity's episodic memories
            </div>
          )}
        </div>
      </div>
    </Panel>
  );
}
