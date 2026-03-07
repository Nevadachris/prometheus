/** Stream of Consciousness — live internal monologue feed. */

import { useEntityStore } from '../../stores/entityStore';
import { Panel } from '../shared/Panel';
import { StreamEntryComponent } from './StreamEntry';

export function ConsciousnessPanel() {
  const stream = useEntityStore((s) => s.stream);

  return (
    <Panel title="Stream of Consciousness" icon="💭" className="flex flex-col">
      <div className="max-h-[500px] overflow-y-auto -mx-4 px-4 space-y-0">
        {stream.length === 0 ? (
          <div className="text-text-muted text-sm text-center py-12">
            <div className="text-2xl mb-2">🌊</div>
            Waiting for thoughts to emerge...
          </div>
        ) : (
          stream.map((entry) => (
            <StreamEntryComponent key={entry.id} entry={entry} />
          ))
        )}
      </div>
    </Panel>
  );
}
