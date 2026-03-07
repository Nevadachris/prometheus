/** Mind State Dashboard — drives, emotions, heartbeat indicator. */

import { useEntityStore } from '../../stores/entityStore';
import { Panel } from '../shared/Panel';
import { DriveBar } from './DriveBar';
import { EmotionViz } from './EmotionViz';
import { Heartbeat } from './Heartbeat';

const DRIVE_ORDER = ['curiosity', 'social', 'competence', 'autonomy', 'novelty', 'rest', 'expression'];

export function MindStatePanel() {
  const state = useEntityStore((s) => s.state);

  if (!state) {
    return (
      <Panel title="Mind State" icon="🧠">
        <div className="text-text-muted text-sm text-center py-8">
          Waiting for connection...
        </div>
      </Panel>
    );
  }

  const activeDrives = new Set(state.active_drives);

  return (
    <Panel
      title="Mind State"
      icon="🧠"
      headerRight={
        <Heartbeat
          tickRate={state.tick_rate}
          isRunning={state.is_running}
          tickNumber={state.tick_number}
        />
      }
    >
      <div className="space-y-6">
        {/* Drive levels */}
        <div>
          <h3 className="text-xs font-semibold text-text-muted uppercase tracking-wider mb-3">
            Drives
          </h3>
          <div className="space-y-2.5">
            {DRIVE_ORDER.map((name) => (
              <DriveBar
                key={name}
                name={name}
                value={state.drives[name] ?? 0}
                isActive={activeDrives.has(name)}
              />
            ))}
          </div>
        </div>

        {/* Emotional state */}
        <div>
          <h3 className="text-xs font-semibold text-text-muted uppercase tracking-wider mb-3">
            Emotions
          </h3>
          <EmotionViz emotions={state.emotions} mood={state.mood} />
        </div>

        {/* Working memory */}
        {state.working_memory.length > 0 && (
          <div>
            <h3 className="text-xs font-semibold text-text-muted uppercase tracking-wider mb-2">
              Working Memory
            </h3>
            <div className="space-y-1">
              {state.working_memory.slice(0, 5).map((item, i) => (
                <div
                  key={i}
                  className="text-xs text-text-secondary bg-bg-secondary rounded px-2 py-1 truncate"
                >
                  {item}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </Panel>
  );
}
