// Names that become file names on the server: as backend app/core/names.py.
const NAME = /^[A-Za-z0-9_-]{1,64}$/;
const DEVICES = new Set(["con", "prn", "aux", "nul", ...Array.from({ length: 9 }, (_, i) => `com${i + 1}`), ...Array.from({ length: 9 }, (_, i) => `lpt${i + 1}`)]);

export function isSafeName(name: string): boolean {
  return NAME.test(name) && !DEVICES.has(name.toLowerCase());
}
