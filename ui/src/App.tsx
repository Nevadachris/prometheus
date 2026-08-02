/** Prometheus Observer UI — Main Application Layout */

import { useWebSocket } from './hooks/useWebSocket';
import { useEntityState } from './hooks/useEntityState';
import { MindStatePanel } from './components/MindState/MindStatePanel';
import { ConsciousnessPanel } from './components/Consciousness/ConsciousnessPanel';
import { ChatPanel } from './components/Chat/ChatPanel';
import { MemoryPanel } from './components/Memory/MemoryPanel';
import { ActivityPanel } from './components/Activity/ActivityPanel';
import { IdentityPanel } from './components/Identity/IdentityPanel';
import { GoalsPanel } from './components/Goals/GoalsPanel';
import { BackgroundPanel } from './components/Background/BackgroundPanel';
import { StatusDot } from './components/shared/StatusDot';

function App() {
  const { sendMessage } = useWebSocket();
  const { connected, state } = useEntityState();

  return (
    <div className="min-h-screen bg-bg-primary">
      {/* Header */}
      <header className="border-b border-border bg-bg-secondary/80 backdrop-blur-sm sticky top-0 z-50">
        <div className="max-w-[1800px] mx-auto px-6 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <h1 className="text-lg font-bold tracking-tight">
              <span className="text-accent-cyan">Prometheus</span>
              <span className="text-text-muted font-normal ml-2 text-sm">The Observer</span>
            </h1>
          </div>
          <div className="flex items-center gap-4">
            {state?.active_goal_title && (
              <span
                className="text-xs text-text-secondary truncate max-w-[24rem] hidden md:inline"
                title="the goal shaping this tick"
              >
                🎯 {state.active_goal_title}
              </span>
            )}
            {state?.halted_by_kill_file && (
              <span className="text-xs px-2 py-0.5 rounded-full bg-accent-red/15 text-accent-red border border-accent-red/30">
                halted — data/STOP
              </span>
            )}
            {state && (
              <span className="text-xs text-text-muted font-mono">
                {state.identity?.name || 'Entity'}
              </span>
            )}
            <StatusDot
              connected={connected}
              label={connected ? 'Connected' : 'Disconnected'}
            />
          </div>
        </div>
      </header>

      {/* Main content */}
      <main className="max-w-[1800px] mx-auto p-6">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left column — Mind State + Identity */}
          <div className="lg:col-span-3 space-y-6">
            <MindStatePanel />
            <IdentityPanel />
          </div>

          {/* Center column — Consciousness + Goals + Chat */}
          <div className="lg:col-span-5 space-y-6">
            <ConsciousnessPanel />
            <GoalsPanel />
            <ChatPanel sendMessage={sendMessage} />
          </div>

          {/* Right column — Background Mind + Memory + Activity */}
          <div className="lg:col-span-4 space-y-6">
            <BackgroundPanel />
            <MemoryPanel />
            <ActivityPanel />
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-border mt-12 py-4">
        <div className="max-w-[1800px] mx-auto px-6 flex items-center justify-between text-xs text-text-muted">
          <span>Prometheus v0.1.0</span>
          <span>Cognitive Architecture for Autonomous Digital Beings</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
