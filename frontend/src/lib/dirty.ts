// Pages report unsaved work here so route changes and tab closes can warn.
import { useEffect } from "react";

const dirty = new Map<string, string>(); // key -> what is unsaved

export function setDirty(key: string, what: string | null): void {
  if (what) dirty.set(key, what);
  else dirty.delete(key);
}

/** Description of unsaved work, or null when nothing is unsaved. */
export function unsavedWork(): string | null {
  return dirty.size ? [...dirty.values()].join(", ") : null;
}

/** Register `what` as unsaved while `isDirty`; cleared on unmount. */
export function useDirty(key: string, isDirty: boolean, what: string): void {
  useEffect(() => {
    setDirty(key, isDirty ? what : null);
    return () => setDirty(key, null);
  }, [key, isDirty, what]);
}
