/** Chat Panel — communicate with the entity. */

import { useState, useRef, useEffect } from 'react';
import { motion } from 'framer-motion';
import { useEntityStore } from '../../stores/entityStore';
import { Panel } from '../shared/Panel';

interface ChatPanelProps {
  sendMessage: (content: string) => void;
}

export function ChatPanel({ sendMessage }: ChatPanelProps) {
  const [input, setInput] = useState('');
  const messages = useEntityStore((s) => s.chatMessages);
  const connected = useEntityStore((s) => s.connected);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSend = () => {
    const text = input.trim();
    if (!text || !connected) return;
    sendMessage(text);
    setInput('');
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <Panel title="Chat" icon="💬">
      <div className="flex flex-col h-[400px]">
        {/* Messages */}
        <div className="flex-1 overflow-y-auto space-y-3 mb-3 -mx-4 px-4">
          {messages.length === 0 && (
            <div className="text-text-muted text-sm text-center py-12">
              <div className="text-2xl mb-2">👋</div>
              Say hello to the entity...
            </div>
          )}
          {messages.map((msg) => (
            <motion.div
              key={msg.id}
              initial={{ opacity: 0, y: 5 }}
              animate={{ opacity: 1, y: 0 }}
              className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              <div
                className={`max-w-[80%] rounded-xl px-3 py-2 text-sm ${
                  msg.role === 'user'
                    ? 'bg-accent-cyan/15 text-accent-cyan border border-accent-cyan/30'
                    : 'bg-bg-secondary text-text-primary border border-border'
                }`}
              >
                <p className="leading-relaxed">{msg.content}</p>
                <div className="flex items-center gap-2 mt-1">
                  <span className="text-[10px] text-text-muted font-mono">
                    {new Date(msg.timestamp).toLocaleTimeString()}
                  </span>
                  {msg.mood && (
                    <span className="text-[10px] text-text-muted">{msg.mood}</span>
                  )}
                </div>
              </div>
            </motion.div>
          ))}
          <div ref={bottomRef} />
        </div>

        {/* Input */}
        <div className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={connected ? 'Type a message...' : 'Not connected'}
            disabled={!connected}
            className="flex-1 bg-bg-secondary border border-border rounded-lg px-3 py-2 text-sm text-text-primary placeholder-text-muted focus:outline-none focus:border-accent-cyan transition-colors"
          />
          <button
            onClick={handleSend}
            disabled={!connected || !input.trim()}
            className="px-4 py-2 bg-accent-cyan/20 text-accent-cyan rounded-lg text-sm font-medium hover:bg-accent-cyan/30 disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
          >
            Send
          </button>
        </div>
      </div>
    </Panel>
  );
}
