/** Hook for accessing drive state and history. */

import { useEntityStore } from '../stores/entityStore';

export function useDrives() {
  const drives = useEntityStore((s) => s.state?.drives);
  const activeDrives = useEntityStore((s) => s.state?.active_drives ?? []);
  const dominantDrive = useEntityStore((s) => s.state?.dominant_drive);
  const driveHistory = useEntityStore((s) => s.driveHistory);

  return {
    drives,
    activeDrives,
    dominantDrive,
    driveHistory,
  };
}
