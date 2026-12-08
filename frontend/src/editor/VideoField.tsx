// "video" widget: pick a library video or picture for a Video / image node, or upload one.
import { useEffect, useRef, useState } from "react";
import { api, errorText, type Video } from "../api";
import { Button } from "../components/ui";

export function VideoField({ id, value, readOnly, onChange }: {
  id: string; value: unknown; readOnly: boolean; onChange: (v: string) => void;
}) {
  const [videos, setVideos] = useState<Video[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const file = useRef<HTMLInputElement>(null);
  const current = typeof value === "string" ? value : "";
  useEffect(() => { api.videos().then(setVideos, (e) => setProblem(errorText(e))); }, []);
  const upload = async (f: File) => {
    setBusy(true);
    setProblem("");
    try {
      const v = await api.uploadVideo(f);
      setVideos((list) => [v, ...(list ?? [])]);
      onChange(v.id);
    } catch (e) {
      setProblem(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  const missing = current && videos && !videos.some((v) => v.id === current);
  return (
    <div className="flex flex-col gap-1">
      <div className="flex gap-1">
        <select id={id} className="field min-w-0 flex-1" disabled={readOnly} value={current} aria-invalid={!current || Boolean(missing)}
          onChange={(e) => onChange(e.target.value)} title="Plays on a loop as this node's camera">
          <option value="">{videos === null ? "Loading…" : "Pick a video or picture"}</option>
          {missing && <option value={current}>{current} (missing)</option>}
          {videos?.map((v) => <option key={v.id} value={v.id}>{v.name} · {v.width}x{v.height} · {v.duration_s.toFixed(1)} s</option>)}
        </select>
        <Button className="w-24" disabled={readOnly || busy} onClick={() => file.current?.click()} title="Add a video or picture to the library">
          {busy ? "Uploading…" : "Upload…"}
        </Button>
        <input ref={file} type="file" accept="video/*,image/*" hidden onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) void upload(f); }} />
      </div>
      {problem && <div className="truncate text-xs text-danger" title={problem}>{problem}</div>}
    </div>
  );
}
