/** Reusable panel container with consistent styling. */

import { motion } from 'framer-motion';
import type { ReactNode } from 'react';

interface PanelProps {
  title: string;
  icon?: string;
  children: ReactNode;
  className?: string;
  headerRight?: ReactNode;
}

export function Panel({ title, icon, children, className = '', headerRight }: PanelProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
      className={`bg-bg-card border border-border rounded-xl overflow-hidden ${className}`}
    >
      <div className="flex items-center justify-between px-4 py-3 border-b border-border">
        <h2 className="text-sm font-semibold text-text-secondary uppercase tracking-wider">
          {icon && <span className="mr-2">{icon}</span>}
          {title}
        </h2>
        {headerRight}
      </div>
      <div className="p-4">{children}</div>
    </motion.div>
  );
}
