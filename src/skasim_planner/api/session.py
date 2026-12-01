"""Isolated per-session temporary storage for uploaded and inline sky models."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..models import (
    InlineSourceInput,
    SkyModelDescriptor,
    build_inline_catalogue,
    demo_catalogue,
    demo_frii,
    demo_hi,
    load_alpha_fits,
    load_catalogue,
    load_continuum_i_alpha,
    load_spectral_cube,
    load_stokes_i_fits,
)


@dataclass
class StoredModel:
    model_id: str
    descriptor: SkyModelDescriptor
    enabled: bool = True
    color_index: int = 0
    file_path: Path | None = None
    alpha_path: Path | None = None
    inline_sources: list[dict] | None = None


@dataclass
class SessionBucket:
    session_id: str
    root_dir: Path
    created_at: float = field(default_factory=time.monotonic)
    last_access: float = field(default_factory=time.monotonic)
    models: dict[str, StoredModel] = field(default_factory=dict)
    next_color: int = 0


class SessionStore:
    """Thread-safe, per-session isolated store with TTL cleanup and upload size caps.

    Designed with zero cross-session shared mutable state so the same FastAPI app
    works both locally and behind a multi-user reverse proxy on espSRC.
    """

    def __init__(
        self,
        *,
        max_upload_bytes: int = 256 * 1024 * 1024,
        ttl_seconds: float = 3600.0,
        allow_local_paths: bool = False,
        base_dir: Path | None = None,
    ) -> None:
        self.max_upload_bytes = int(max_upload_bytes)
        self.ttl_seconds = float(ttl_seconds)
        self.allow_local_paths = bool(allow_local_paths)
        self._owns_base = base_dir is None
        self._base_dir = (
            Path(base_dir)
            if base_dir is not None
            else Path(tempfile.mkdtemp(prefix="skasim_planner_sessions_"))
        )
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, SessionBucket] = {}
        self._lock = threading.RLock()

    def close(self) -> None:
        """Remove all temporary session files owned by this store."""
        with self._lock:
            for bucket in list(self._sessions.values()):
                shutil.rmtree(bucket.root_dir, ignore_errors=True)
            self._sessions.clear()
            if self._owns_base:
                shutil.rmtree(self._base_dir, ignore_errors=True)

    def cleanup_expired(self) -> int:
        """Remove expired sessions and return how many were purged."""
        now = time.monotonic()
        removed = 0
        with self._lock:
            expired = [
                sid
                for sid, bucket in self._sessions.items()
                if now - bucket.last_access > self.ttl_seconds
            ]
            for sid in expired:
                bucket = self._sessions.pop(sid)
                shutil.rmtree(bucket.root_dir, ignore_errors=True)
                removed += 1
        return removed

    def get_or_create(self, session_id: str | None = None) -> SessionBucket:
        self.cleanup_expired()
        with self._lock:
            if session_id and session_id in self._sessions:
                bucket = self._sessions[session_id]
                bucket.last_access = time.monotonic()
                return bucket
            sid = session_id if (session_id and _is_safe_id(session_id)) else uuid.uuid4().hex
            root = self._base_dir / sid
            root.mkdir(parents=True, exist_ok=True)
            bucket = SessionBucket(session_id=sid, root_dir=root)
            self._sessions[sid] = bucket
            return bucket

    def get(self, session_id: str | None) -> SessionBucket | None:
        if not session_id:
            return None
        self.cleanup_expired()
        with self._lock:
            bucket = self._sessions.get(session_id)
            if bucket is not None:
                bucket.last_access = time.monotonic()
            return bucket

    def load_demos(
        self,
        session_id: str | None = None,
        *,
        center_ra_deg: float = 150.0,
        center_dec_deg: float = -30.0,
        hi_freq_mhz: float = 1393.24,
    ) -> tuple[str, list[StoredModel]]:
        bucket = self.get_or_create(session_id)
        with self._lock:
            # Replace any existing demo models cleanly without dropping user uploads.
            for mid in [k for k, v in bucket.models.items() if v.descriptor.demo]:
                del bucket.models[mid]
            demos = [
                ("demo_catalogue", demo_catalogue(center_ra_deg, center_dec_deg)),
                ("demo_frii", demo_frii(center_ra_deg, center_dec_deg)),
                ("demo_hi", demo_hi(center_ra_deg, center_dec_deg)),
            ]
            created: list[StoredModel] = []
            for mid, desc in demos:
                color = bucket.next_color % 6
                bucket.next_color += 1
                entry = StoredModel(model_id=mid, descriptor=desc, enabled=True, color_index=color)
                bucket.models[mid] = entry
                created.append(entry)
            return bucket.session_id, created

    def add_uploaded_file(
        self,
        session_id: str | None,
        *,
        filename: str,
        content: bytes,
        kind: str = "auto",
        reference_frequency_hz: float | None = None,
        attach_to_model_id: str | None = None,
    ) -> tuple[str, StoredModel]:
        if len(content) > self.max_upload_bytes:
            raise ValueError(
                f"Upload exceeds maximum allowed size of "
                f"{self.max_upload_bytes / (1024 * 1024):.1f} MB."
            )
        bucket = self.get_or_create(session_id)
        safe_name = Path(filename or "upload.dat").name
        model_id = uuid.uuid4().hex[:12]
        dest = bucket.root_dir / f"{model_id}_{safe_name}"
        dest.write_bytes(content)
        return self._register_path(
            bucket,
            model_id=model_id,
            path=dest,
            display_name=safe_name,
            kind=kind,
            reference_frequency_hz=reference_frequency_hz,
            attach_to_model_id=attach_to_model_id,
        )

    def add_local_path(
        self,
        session_id: str | None,
        *,
        path_str: str,
        kind: str = "auto",
        reference_frequency_hz: float | None = None,
        attach_to_model_id: str | None = None,
    ) -> tuple[str, StoredModel]:
        if not self.allow_local_paths:
            raise PermissionError(
                "Local filesystem path loading is disabled outside localhost mode."
            )
        path = Path(path_str).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        bucket = self.get_or_create(session_id)
        model_id = uuid.uuid4().hex[:12]
        return self._register_path(
            bucket,
            model_id=model_id,
            path=path,
            display_name=path.name,
            kind=kind,
            reference_frequency_hz=reference_frequency_hz,
            attach_to_model_id=attach_to_model_id,
        )

    def _register_path(
        self,
        bucket: SessionBucket,
        *,
        model_id: str,
        path: Path,
        display_name: str,
        kind: str,
        reference_frequency_hz: float | None,
        attach_to_model_id: str | None,
    ) -> tuple[str, StoredModel]:
        with self._lock:
            if attach_to_model_id is not None:
                parent = bucket.models.get(attach_to_model_id)
                if parent is None or parent.file_path is None:
                    raise KeyError(
                        f"Cannot attach alpha map: target model {attach_to_model_id!r} not found."
                    )
                desc = load_continuum_i_alpha(
                    parent.file_path,
                    path,
                    reference_frequency_hz=reference_frequency_hz or 1.4e9,
                    name=parent.descriptor.name,
                )
                parent.descriptor = desc
                parent.alpha_path = path
                return bucket.session_id, parent

            desc = _load_by_kind(path, kind, display_name, reference_frequency_hz)
            color = bucket.next_color % 6
            bucket.next_color += 1
            entry = StoredModel(
                model_id=model_id,
                descriptor=desc,
                enabled=True,
                color_index=color,
                file_path=path,
            )
            bucket.models[model_id] = entry
            return bucket.session_id, entry

    def upsert_inline_catalogue(
        self,
        session_id: str | None,
        *,
        name: str,
        sources: list[InlineSourceInput],
        center_ra_deg: float,
        center_dec_deg: float,
        model_id: str | None = None,
    ) -> tuple[str, StoredModel]:
        bucket = self.get_or_create(session_id)
        desc = build_inline_catalogue(
            sources,
            center_ra_deg=center_ra_deg,
            center_dec_deg=center_dec_deg,
            name=name,
        )
        raw_sources = [s.model_dump() for s in sources]
        with self._lock:
            if model_id and model_id in bucket.models:
                entry = bucket.models[model_id]
                entry.descriptor = desc
                entry.inline_sources = raw_sources
                return bucket.session_id, entry
            mid = model_id or f"inline_{uuid.uuid4().hex[:8]}"
            color = bucket.next_color % 6
            bucket.next_color += 1
            entry = StoredModel(
                model_id=mid,
                descriptor=desc,
                enabled=True,
                color_index=color,
                inline_sources=raw_sources,
            )
            bucket.models[mid] = entry
            return bucket.session_id, entry

    def set_enabled(self, session_id: str, model_id: str, enabled: bool) -> StoredModel:
        bucket = self.get(session_id)
        if bucket is None or model_id not in bucket.models:
            raise KeyError(f"Model {model_id!r} not found.")
        with self._lock:
            entry = bucket.models[model_id]
            entry.enabled = bool(enabled)
            return entry

    def delete_model(self, session_id: str, model_id: str) -> None:
        bucket = self.get(session_id)
        if bucket is None or model_id not in bucket.models:
            raise KeyError(f"Model {model_id!r} not found.")
        with self._lock:
            entry = bucket.models.pop(model_id)
            for p in (entry.file_path, entry.alpha_path):
                if p is not None and p.parent == bucket.root_dir:
                    p.unlink(missing_ok=True)

    def resolve_models(
        self,
        session_id: str | None,
        model_ids: list[str] | None = None,
    ) -> tuple[SkyModelDescriptor, ...]:
        bucket = self.get(session_id)
        if bucket is None:
            return ()
        with self._lock:
            if model_ids is None:
                return tuple(m.descriptor for m in bucket.models.values() if m.enabled)
            selected = []
            for mid in model_ids:
                item = bucket.models.get(mid)
                if item is not None and item.enabled:
                    selected.append(item.descriptor)
            return tuple(selected)


def _is_safe_id(value: str) -> bool:
    return 1 <= len(value) <= 64 and all(c.isalnum() or c in "-_" for c in value)


def _load_by_kind(
    path: Path,
    kind: str,
    name: str,
    reference_frequency_hz: float | None,
) -> SkyModelDescriptor:
    suffix = path.suffix.lower()
    if kind == "catalogue" or (kind == "auto" and suffix in {".json", ".csv", ".txt"}):
        return load_catalogue(path)
    if kind == "spectral_cube":
        return load_spectral_cube(path, name=name)
    if kind == "alpha":
        return load_alpha_fits(path, name=name)
    if kind == "static_stokes_maps":
        return load_stokes_i_fits(path, name=name)
    # Auto-detect FITS dimensionality: >=3 non-degenerate axes with spectral axis -> cube.
    from astropy.io import fits

    with fits.open(path) as hdul:
        hdu = next((h for h in hdul if h.data is not None), None)
        if hdu is None:
            raise ValueError(f"No image data found in FITS file {name}.")
        header = hdu.header
        naxis = int(header.get("NAXIS", 0))
        has_spectral_axis = any(
            any(
                tok in str(header.get(f"CTYPE{ax}", "")).upper()
                for tok in ("FREQ", "VEL", "VRAD", "VOPT", "FELO", "ZOPT")
            )
            and int(header.get(f"NAXIS{ax}", 1)) > 1
            for ax in range(3, naxis + 1)
        )
    if has_spectral_axis:
        return load_spectral_cube(path, name=name)
    bunit = str(header.get("BUNIT", "")).strip()
    if kind == "auto" and bunit == "" and "alpha" in name.lower():
        return load_alpha_fits(path, name=name)
    desc = load_stokes_i_fits(path, name=name)
    if reference_frequency_hz is not None and desc.reference_frequency_hz is None:
        return SkyModelDescriptor(
            kind=desc.kind,
            name=desc.name,
            path=desc.path,
            data=desc.data,
            wcs=desc.wcs,
            bunit=desc.bunit,
            sources=desc.sources,
            alpha=desc.alpha,
            reference_frequency_hz=reference_frequency_hz,
            frequencies_hz=desc.frequencies_hz,
            frequency_edges_hz=desc.frequency_edges_hz,
            specsys=desc.specsys,
            checks=desc.checks,
            demo=desc.demo,
        )
    return desc
