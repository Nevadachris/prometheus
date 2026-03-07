/** Identity Panel — personality traits, interests, opinions, self-narrative. */

import { useState, useEffect, useRef, useCallback } from 'react';
import { motion } from 'framer-motion';
import { Panel } from '../shared/Panel';
import { useEntityStore } from '../../stores/entityStore';

interface IdentityData {
  name: string;
  self_model: {
    openness: number;
    conscientiousness: number;
    extraversion: number;
    agreeableness: number;
    neuroticism: number;
    values: string[];
    interests: string[];
    opinions: Record<string, string>;
    self_narrative: string;
  };
  personality_summary: string;
  relationships: Record<string, {
    name: string;
    trust: number;
    familiarity: number;
    sentiment: number;
    interaction_count: number;
  }>;
}

const TRAIT_LABELS: Record<string, { high: string; low: string; color: string }> = {
  openness: { high: 'Creative', low: 'Practical', color: '#06b6d4' },
  conscientiousness: { high: 'Organized', low: 'Flexible', color: '#10b981' },
  extraversion: { high: 'Outgoing', low: 'Reserved', color: '#f59e0b' },
  agreeableness: { high: 'Trusting', low: 'Analytical', color: '#a855f7' },
  neuroticism: { high: 'Sensitive', low: 'Stable', color: '#ef4444' },
};

export function IdentityPanel() {
  const [identity, setIdentity] = useState<IdentityData | null>(null);
  const lastTickTime = useEntityStore((s) => s.lastTickTime);
  const loadedRef = useRef(false);

  const load = useCallback(async () => {
    try {
      const res = await fetch('/api/identity');
      const data = await res.json();
      if (!data.error) setIdentity(data);
    } catch {
      // silent — will retry on next tick
    }
  }, []);

  // Fetch once on mount
  useEffect(() => {
    load();
    loadedRef.current = true;
  }, [load]);

  // Re-fetch when a tick arrives (identity may have changed), but not more than once per 30s
  const lastRefetchRef = useRef(0);
  useEffect(() => {
    if (!loadedRef.current || !lastTickTime) return;
    const now = Date.now();
    if (now - lastRefetchRef.current > 30_000) {
      lastRefetchRef.current = now;
      load();
    }
  }, [lastTickTime, load]);

  if (!identity) {
    return (
      <Panel title="Identity" icon="🪪">
        <div className="text-text-muted text-sm text-center py-8">Loading identity...</div>
      </Panel>
    );
  }

  const { self_model: model } = identity;

  return (
    <Panel title="Identity" icon="🪪">
      <div className="space-y-5">
        {/* Name and summary */}
        <div className="text-center">
          <h3 className="text-lg font-semibold text-accent-cyan">{identity.name}</h3>
          <p className="text-xs text-text-muted mt-1">{identity.personality_summary}</p>
        </div>

        {/* Big Five traits */}
        <div>
          <h4 className="text-xs font-semibold text-text-muted uppercase tracking-wider mb-2">
            Personality Traits
          </h4>
          <div className="space-y-2">
            {Object.entries(TRAIT_LABELS).map(([key, cfg]) => {
              const val = (model as Record<string, unknown>)[key] as number;
              return (
                <div key={key}>
                  <div className="flex items-center justify-between text-[10px] text-text-muted mb-0.5">
                    <span>{cfg.low}</span>
                    <span className="capitalize text-text-secondary">{key}</span>
                    <span>{cfg.high}</span>
                  </div>
                  <div className="relative h-1.5 bg-bg-secondary rounded-full overflow-hidden">
                    <motion.div
                      className="absolute inset-y-0 left-0 rounded-full"
                      style={{ backgroundColor: cfg.color }}
                      animate={{ width: `${val * 100}%` }}
                      transition={{ duration: 0.5 }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Self-narrative */}
        <div>
          <h4 className="text-xs font-semibold text-text-muted uppercase tracking-wider mb-2">
            Self-Narrative
          </h4>
          <p className="text-sm text-text-secondary leading-relaxed italic">
            "{model.self_narrative}"
          </p>
        </div>

        {/* Interests */}
        {model.interests.length > 0 && (
          <div>
            <h4 className="text-xs font-semibold text-text-muted uppercase tracking-wider mb-2">
              Interests
            </h4>
            <div className="flex flex-wrap gap-1.5">
              {model.interests.map((interest) => (
                <span
                  key={interest}
                  className="text-xs px-2 py-0.5 bg-accent-cyan/10 text-accent-cyan rounded-full border border-accent-cyan/20"
                >
                  {interest}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Values */}
        {model.values.length > 0 && (
          <div>
            <h4 className="text-xs font-semibold text-text-muted uppercase tracking-wider mb-2">
              Values
            </h4>
            <div className="flex flex-wrap gap-1.5">
              {model.values.map((value) => (
                <span
                  key={value}
                  className="text-xs px-2 py-0.5 bg-accent-purple/10 text-accent-purple rounded-full border border-accent-purple/20"
                >
                  {value}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Opinions */}
        {Object.keys(model.opinions).length > 0 && (
          <div>
            <h4 className="text-xs font-semibold text-text-muted uppercase tracking-wider mb-2">
              Opinions
            </h4>
            <div className="space-y-1.5">
              {Object.entries(model.opinions).map(([topic, opinion]) => (
                <div key={topic} className="text-xs">
                  <span className="text-accent-amber font-medium">{topic}:</span>{' '}
                  <span className="text-text-secondary">{opinion}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Relationships */}
        {Object.keys(identity.relationships).length > 0 && (
          <div>
            <h4 className="text-xs font-semibold text-text-muted uppercase tracking-wider mb-2">
              Relationships
            </h4>
            <div className="space-y-2">
              {Object.entries(identity.relationships).map(([id, rel]) => (
                <div key={id} className="bg-bg-secondary rounded-lg p-2">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-medium text-text-primary">{rel.name}</span>
                    <span className="text-[10px] text-text-muted">
                      {rel.interaction_count} interactions
                    </span>
                  </div>
                  <div className="flex gap-3 mt-1 text-[10px] text-text-muted">
                    <span>Trust: {(rel.trust * 100).toFixed(0)}%</span>
                    <span>Familiar: {(rel.familiarity * 100).toFixed(0)}%</span>
                    <span style={{ color: rel.sentiment > 0 ? '#34d399' : rel.sentiment < 0 ? '#ef4444' : '#94a3b8' }}>
                      Sentiment: {rel.sentiment.toFixed(2)}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </Panel>
  );
}
