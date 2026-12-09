// A simple line icon per node type, so nodes are told apart at a glance (HMI screens).
// Matched by type keyword, first match wins; unknown types fall back to their stage.

const PATHS: [RegExp, string][] = [
  [/probe/, "M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM15.5 15.5 20 20M8 10.5h5M10.5 8v5"],
  [/input\.media/, "M4 5h16v14H4zM4 9h16M8 5v4M12 5v4M16 5v4M10 12.5v4l3.5-2z"],
  [/input\.window|camera/, "M4 8h3l2-2h6l2 2h3v11H4zM12 10.5a3 3 0 1 0 0 6 3 3 0 0 0 0-6z"],
  [/input\.observations|replay/, "M4 6h16M4 12h10M4 18h7M17 14l4 3-4 3z"],
  [/roi_crop|crop/, "M7 3v14h14M3 7h14v14"],
  [/continuous_window|evidence_window/, "M3 6h6v12H3zM9 6h6v12H9zM15 6h6v12h-6z"],
  [/vision_task/, "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM9.5 12l2 2 3-4"],
  [/event_crops|ask_image|answer/, "M4 5h16v11H8l-4 4zM8 10h8"],
  [/motion/, "M3 12c3-6 6 6 9 0s6 6 9 0M3 17c3-6 6 6 9 0"],
  [/check_condition|validate/, "M5 12.5l4 4L19 7"],
  [/observe_state|state/, "M4 9h16v6H4zM14 9v6"],
  [/observe_actions|action|match_action/, "M13 3 6 13h5l-1 8 7-10h-5z"],
  [/measure/, "M4 16 16 4l4 4L8 20zM8 12l2 2M11 9l2 2M14 6l2 2"],
  [/raw_prompt|observe$|inference\.observe/, "M4 4h16v12H8l-4 4zM8 8h8M8 12h5"],
  [/detect|detection/, "M4 4h6M4 4v6M20 4h-6M20 4v6M4 20h6M4 20v-6M20 20h-6M20 20v-6M9 9h6v6H9z"],
  [/pose/, "M12 4a2 2 0 1 0 0 4 2 2 0 0 0 0-4zM12 8v7M7 11h10M12 15l-4 6M12 15l4 6"],
  [/embed/, "M4 7h3M4 12h6M4 17h4M13 5v14M17 9v6M21 7v10"],
  [/match_examples|match/, "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10zM12 11v2"],
  [/zones/, "M4 7 11 3l9 5-2 10-9 3-5-7z"],
  [/contact/, "M8 13V6a1.5 1.5 0 0 1 3 0v5M11 11V4.5a1.5 1.5 0 0 1 3 0V11M14 11V6a1.5 1.5 0 0 1 3 0v8a6 6 0 0 1-12 0v-2a1.5 1.5 0 0 1 3 0"],
  [/associate|merge_observations|fuse|correlate/, "M6 4v4a4 4 0 0 0 4 4h4a4 4 0 0 1 4 4v4M18 4v4a4 4 0 0 1-4 4"],
  [/track_occurrences|finalize/, "M4 6h4v4H4zM10 8h10M4 14h4v4H4zM10 16h10"],
  [/counter|count/, "M5 9h14M5 15h14M10 4 8 20M16 4l-2 16"],
  [/timer|idle|schedule/, "M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16zM12 8v4l3 2"],
  [/threshold/, "M3 17h6l3-10 3 10h6M3 12h18"],
  [/gate/, "M5 4v16M19 4v16M5 12h6M13 12h6M11 9v6M13 9v6"],
  [/rule|event_on_change/, "M6 3v6M6 9a3 3 0 1 0 0 6M6 15v6M6 12h6l4-4M12 12l4 4"],
  [/merge_events/, "M4 6h6l4 6-4 6H4M14 12h6"],
  [/process|step_events|procedure/, "M4 5h3v3H4zM10 6.5h10M4 11h3v3H4zM10 12.5h10M4 17h3v3H4zM10 18.5h10"],
  [/event_manager|alert/, "M6 16V11a6 6 0 0 1 12 0v5l2 2H4zM10 20a2 2 0 0 0 4 0"],
  [/store|records/, "M5 6c0-1.7 3.1-3 7-3s7 1.3 7 3-3.1 3-7 3-7-1.3-7-3zM5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3"],
  [/model\./, "M8 3v3M16 3v3M8 18v3M16 18v3M3 8h3M3 16h3M18 8h3M18 16h3M6 6h12v12H6zM10 10h4v4h-4z"],
];

const STAGE: Record<string, string> = {
  input: "M4 8h3l2-2h6l2 2h3v11H4z",
  preprocess: "M4 6h16M7 12h10M10 18h4",
  inference: "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
  logic: "M6 3v6M6 9a3 3 0 1 0 0 6M6 15v6M6 12h12",
  result: "M5 6c0-1.7 3.1-3 7-3s7 1.3 7 3-3.1 3-7 3-7-1.3-7-3zM5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6",
};

export function iconPath(type: string, stage?: string): string {
  for (const [re, d] of PATHS) if (re.test(type)) return d;
  return STAGE[stage ?? type.split(".")[0] ?? ""] ?? "M5 5h14v14H5z";
}

export function NodeIcon({ type, stage, size = 18, className = "" }: { type: string; stage?: string; size?: number; className?: string }) {
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round"
      className={`shrink-0 ${className}`} aria-hidden data-testid="node-icon">
      <path d={iconPath(type, stage)} />
    </svg>
  );
}
