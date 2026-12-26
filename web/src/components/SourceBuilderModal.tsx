import { useEffect, useState } from "react";
import type { InlineSourceInput } from "../api/client";
import { BufferedNumberInput } from "./BufferedNumberInput";

interface Props {
  initialName?: string;
  initialSources?: InlineSourceInput[];
  refFreqMhz: number;
  onClose: () => void;
  onSave: (name: string, sources: InlineSourceInput[]) => Promise<void>;
}

const emptySource = (refFreqMhz: number): InlineSourceInput => ({
  east_offset_arcsec: 0,
  north_offset_arcsec: 0,
  flux_jy: 0.001,
  reference_frequency_hz: refFreqMhz * 1e6,
  spectral_index: -0.7,
  major_axis_arcsec: 0,
  minor_axis_arcsec: 0,
  pa_deg: 0,
});

export function SourceBuilderModal({
  initialName = "Custom sources",
  initialSources,
  refFreqMhz,
  onClose,
  onSave,
}: Props) {
  const [name, setName] = useState(initialName);
  const [rows, setRows] = useState<InlineSourceInput[]>(
    initialSources && initialSources.length > 0 ? initialSources : [emptySource(refFreqMhz)],
  );
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const rowRefFreqsMhz = Array.from(
    new Set(rows.map((r) => Number((r.reference_frequency_hz / 1e6).toFixed(3)))),
  );
  const effectiveRefFreqMhz = rowRefFreqsMhz.length === 1 ? rowRefFreqsMhz[0] : refFreqMhz;
  const refFreqLabel =
    rowRefFreqsMhz.length > 1
      ? `per-source (${rowRefFreqsMhz.map((f) => `${f.toFixed(1)}`).join(", ")} MHz)`
      : `${effectiveRefFreqMhz.toFixed(1)} MHz`;

  const updateRow = (idx: number, patch: Partial<InlineSourceInput>) => {
    setRows((prev) => prev.map((r, i) => (i === idx ? { ...r, ...patch } : r)));
  };

  const handleSave = async () => {
    setErr(null);
    setSaving(true);
    try {
      const cleaned = rows.map((r) => ({
        ...r,
        minor_axis_arcsec:
          r.major_axis_arcsec > 0
            ? Math.max(0.01, Math.min(r.major_axis_arcsec, r.minor_axis_arcsec || r.major_axis_arcsec))
            : 0,
      }));
      await onSave(name.trim() || "Custom sources", cleaned);
      onClose();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="source-builder-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <span id="source-builder-title">Quick Source Builder (Point &amp; Gaussian Catalogue)</span>
          <button className="btn btn-sm" onClick={onClose} aria-label="Close source builder">
            ✕
          </button>
        </div>
        <div className="modal-body">
          <div className="field-row">
            <div className="field">
              <label>Model name</label>
              <input value={name} onChange={(e) => setName(e.target.value)} />
            </div>
            <div className="field" style={{ justifyContent: "flex-end" }}>
              <label>Quick templates</label>
              <div className="chip-row">
                <button
                  className="chip"
                  onClick={() =>
                    setRows([
                      { ...emptySource(refFreqMhz), flux_jy: 0.0001 },
                      {
                        ...emptySource(refFreqMhz),
                        east_offset_arcsec: 20,
                        north_offset_arcsec: 15,
                        flux_jy: 0.001,
                        major_axis_arcsec: 6,
                        minor_axis_arcsec: 3,
                        pa_deg: 35,
                      },
                    ])
                  }
                >
                  Point + 6″ galaxy
                </button>
                <button
                  className="chip"
                  onClick={() =>
                    setRows([
                      {
                        ...emptySource(refFreqMhz),
                        east_offset_arcsec: -15,
                        north_offset_arcsec: 0,
                        flux_jy: 0.005,
                        major_axis_arcsec: 8,
                        minor_axis_arcsec: 5,
                        pa_deg: 90,
                        spectral_index: -0.9,
                      },
                      {
                        ...emptySource(refFreqMhz),
                        east_offset_arcsec: 15,
                        north_offset_arcsec: 0,
                        flux_jy: 0.005,
                        major_axis_arcsec: 8,
                        minor_axis_arcsec: 5,
                        pa_deg: 90,
                        spectral_index: -0.9,
                      },
                      {
                        ...emptySource(refFreqMhz),
                        flux_jy: 0.002,
                        spectral_index: 0.0,
                      },
                    ])
                  }
                >
                  Double-lobe AGN
                </button>
              </div>
            </div>
          </div>

          <table className="data-table">
            <thead>
              <tr>
                <th>ΔE (″)</th>
                <th>ΔN (″)</th>
                <th>Flux (mJy)</th>
                <th>α</th>
                <th>Maj (″)</th>
                <th>Min (″)</th>
                <th>PA (°)</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {rows.map((r, idx) => (
                <tr key={idx}>
                  <td>
                    <BufferedNumberInput
                      step={1}
                      value={r.east_offset_arcsec}
                      aria-label="East offset (arcsec)"
                      onCommit={(v) => updateRow(idx, { east_offset_arcsec: v })}
                      style={{ width: 68 }}
                    />
                  </td>
                  <td>
                    <BufferedNumberInput
                      step={1}
                      value={r.north_offset_arcsec}
                      aria-label="North offset (arcsec)"
                      onCommit={(v) => updateRow(idx, { north_offset_arcsec: v })}
                      style={{ width: 68 }}
                    />
                  </td>
                  <td>
                    <BufferedNumberInput
                      step={0.05}
                      min={1e-6}
                      value={Number((r.flux_jy * 1e3).toPrecision(5))}
                      aria-label="Flux (mJy)"
                      onCommit={(v) => updateRow(idx, { flux_jy: Math.max(1e-9, v * 1e-3) })}
                      style={{ width: 82 }}
                    />
                  </td>
                  <td>
                    <BufferedNumberInput
                      step={0.1}
                      value={r.spectral_index}
                      aria-label="Spectral index"
                      onCommit={(v) => updateRow(idx, { spectral_index: v })}
                      style={{ width: 60 }}
                    />
                  </td>
                  <td>
                    <BufferedNumberInput
                      step={0.5}
                      min={0}
                      value={r.major_axis_arcsec}
                      aria-label="Major axis (arcsec)"
                      onCommit={(v) =>
                        updateRow(idx, {
                          major_axis_arcsec: v,
                          minor_axis_arcsec: v > 0 ? Math.min(v, r.minor_axis_arcsec || v) : 0,
                        })
                      }
                      style={{ width: 62 }}
                    />
                  </td>
                  <td>
                    <BufferedNumberInput
                      step={0.5}
                      min={0}
                      value={r.minor_axis_arcsec}
                      disabled={r.major_axis_arcsec <= 0}
                      aria-label="Minor axis (arcsec)"
                      onCommit={(v) => updateRow(idx, { minor_axis_arcsec: Math.min(r.major_axis_arcsec, v) })}
                      style={{ width: 62 }}
                    />
                  </td>
                  <td>
                    <BufferedNumberInput
                      step={5}
                      value={r.pa_deg}
                      disabled={r.major_axis_arcsec <= 0}
                      aria-label="Position angle (deg)"
                      onCommit={(v) => updateRow(idx, { pa_deg: v })}
                      style={{ width: 58 }}
                    />
                  </td>
                  <td>
                    <button
                      className="btn btn-sm btn-danger"
                      disabled={rows.length <= 1}
                      onClick={() => setRows((prev) => prev.filter((_, i) => i !== idx))}
                    >
                      ✕
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          <div>
            <button
              className="btn btn-sm"
              onClick={() => setRows((prev) => [...prev, emptySource(effectiveRefFreqMhz)])}
            >
              + Add source
            </button>
            <span style={{ marginLeft: 10, fontSize: 11, color: "var(--ink-muted)" }}>
              Set Maj = 0″ for a point source. Reference frequency: {refFreqLabel}.
            </span>
          </div>

          {err && <div className="badge-err">{err}</div>}
        </div>
        <div className="modal-foot">
          <button className="btn" onClick={onClose}>
            Cancel
          </button>
          <button className="btn btn-primary" disabled={saving} onClick={handleSave}>
            {saving ? "Saving…" : "Add to Sky Models"}
          </button>
        </div>
      </div>
    </div>
  );
}
