"""Isolated per-session temporary storage for uploaded and inline sky models."""

from __future__ import annotations

import json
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
    is_casa_image_dir,
    load_alpha_fits,
    load_casa_image,
    load_catalogue,
    load_continuum_i_alpha,
    load_spectral_cube,
    load_stokes_i_fits,
)


class SessionLimitError(ValueError):
    """The requested addition exceeds a configured storage limit."""


@dataclass
class StoredModel:
    model_id: str
    descriptor: SkyModelDescriptor
    enabled: bool = True
    color_index: int = 0
    file_path: Path | None = None
    alpha_path: Path | None = None
    inline_sources: list[dict] | None = None
    storage_bytes: int = 0
    session_dir: Path | None = None

    def export_path(self, value: str) -> str:
        path = Path(value)
        if path.parent == self.session_dir:
            return "models/" + path.name.split("_", 1)[-1]
        return str(path)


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
        max_session_bytes: int | None = None,
        max_sessions: int = 64,
        ttl_seconds: float = 3600.0,
        allow_local_paths: bool = False,
        base_dir: Path | None = None,
    ) -> None:
        self.max_upload_bytes = int(max_upload_bytes)
        self.max_session_bytes = (
            2 * self.max_upload_bytes if max_session_bytes is None else max_session_bytes
        )
        self.max_sessions = max_sessions
        if min(self.max_upload_bytes, self.max_session_bytes, self.max_sessions) < 1:
            raise ValueError("Session limits must be positive")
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
            if len(self._sessions) >= self.max_sessions:
                oldest = min(self._sessions.values(), key=lambda item: item.last_access)
                del self._sessions[oldest.session_id]
                shutil.rmtree(oldest.root_dir, ignore_errors=True)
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

    def _check_size(self, bucket, entries, *, replacing=()):
        used = sum(m.storage_bytes for mid, m in bucket.models.items() if mid not in replacing)
        if used + sum(entries) > self.max_session_bytes:
            raise SessionLimitError("Models exceed the session storage limit.")

    def load_demos(
        self,
        session_id: str | None = None,
        *,
        center_ra_deg: float = 150.0,
        center_dec_deg: float = -30.0,
        hi_freq_mhz: float = 1393.24,
    ) -> tuple[str, list[StoredModel]]:
        with self._lock:
            bucket = self.get_or_create(session_id)
            # Replace any existing demo models cleanly without dropping user uploads.
            old_ids = [k for k, v in bucket.models.items() if v.descriptor.demo]
            demos = [
                ("demo_catalogue", demo_catalogue(center_ra_deg, center_dec_deg)),
                ("demo_frii", demo_frii(center_ra_deg, center_dec_deg)),
                ("demo_hi", demo_hi(center_ra_deg, center_dec_deg)),
            ]
            self._check_size(
                bucket, [_descriptor_bytes(desc) for _, desc in demos], replacing=old_ids
            )
            for mid in old_ids:
                del bucket.models[mid]
            created: list[StoredModel] = []
            for mid, desc in demos:
                color = bucket.next_color % 6
                bucket.next_color += 1
                entry = StoredModel(
                    model_id=mid,
                    descriptor=desc,
                    storage_bytes=_descriptor_bytes(desc),
                    enabled=True,
                    color_index=color,
                )
                bucket.models[mid] = entry
                created.append(entry)
            return bucket.session_id, created

    def add_uploaded_file(
        self,
        session_id: str | None,
        *,
        filename: str,
        content: bytes | bytearray,
        kind: str = "auto",
        reference_frequency_hz: float | None = None,
        attach_to_model_id: str | None = None,
    ) -> tuple[str, StoredModel]:
        if len(content) > self.max_upload_bytes:
            raise SessionLimitError(
                f"Upload exceeds maximum allowed size of "
                f"{self.max_upload_bytes / (1024 * 1024):.1f} MB."
            )
        with self._lock:
            bucket = self.get_or_create(session_id)
            if attach_to_model_id is None:
                self._check_size(bucket, [len(content)])
            safe_name = Path(filename or "upload.dat").name
            model_id = uuid.uuid4().hex[:12]
            dest = bucket.root_dir / f"{model_id}_{safe_name}"
            try:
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
            except Exception:
                dest.unlink(missing_ok=True)
                raise

    def add_uploaded_directory(
        self,
        session_id: str | None,
        *,
        files: list[tuple[str, bytes | bytearray]],
        kind: str = "auto",
        reference_frequency_hz: float | None = None,
        attach_to_model_id: str | None = None,
    ) -> tuple[str, StoredModel]:
        if not files:
            raise ValueError("Uploaded directory contains no files.")
        total_bytes = sum(len(data) for _, data in files)
        if total_bytes > self.max_upload_bytes:
            raise SessionLimitError(
                f"Upload exceeds maximum allowed size of "
                f"{self.max_upload_bytes / (1024 * 1024):.1f} MB."
            )
        normalized: list[tuple[tuple[str, ...], bytes | bytearray]] = []
        for rel, data in files:
            parts = tuple(
                p for p in Path(rel.replace("\\", "/")).parts if p not in ("", ".", "/", "\\")
            )
            if not parts or ".." in parts:
                raise ValueError(f"Invalid relative path {rel!r} in uploaded directory.")
            normalized.append((parts, data))
        roots = {parts[0] for parts, _ in normalized if len(parts) > 1}
        dir_name = next(iter(roots)) if len(roots) == 1 else "uploaded.model"
        strip_first = len(roots) == 1 and all(len(parts) > 1 for parts, _ in normalized)

        with self._lock:
            bucket = self.get_or_create(session_id)
            if attach_to_model_id is None:
                self._check_size(bucket, [total_bytes])
            model_id = uuid.uuid4().hex[:12]
            safe_dir = Path(dir_name).name or "uploaded.model"
            dest_dir = bucket.root_dir / f"{model_id}_{safe_dir}"
            try:
                dest_dir.mkdir(parents=True, exist_ok=True)
                for parts, data in normalized:
                    sub_parts = parts[1:] if strip_first else parts
                    target = dest_dir.joinpath(*sub_parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                return self._register_path(
                    bucket,
                    model_id=model_id,
                    path=dest_dir,
                    display_name=safe_dir,
                    kind=kind,
                    reference_frequency_hz=reference_frequency_hz,
                    attach_to_model_id=attach_to_model_id,
                )
            except Exception:
                shutil.rmtree(dest_dir, ignore_errors=True)
                raise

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
        if path.is_file() and path.name == "table.dat" and is_casa_image_dir(path.parent):
            path = path.parent
        if not (path.is_file() or is_casa_image_dir(path)):
            raise FileNotFoundError(f"Model file or CASA .model/.image directory not found: {path}")
        with self._lock:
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
        owned = path.parent == bucket.root_dir
        path_bytes = _path_bytes(path) if owned else 0
        if attach_to_model_id is not None:
            parent = bucket.models.get(attach_to_model_id)
            if parent is None or parent.file_path is None:
                raise KeyError(
                    f"Cannot attach companion map: target model {attach_to_model_id!r} not found."
                )
            if parent.descriptor.kind == "casa_taylor_terms" or is_casa_image_dir(parent.file_path):
                desc = load_casa_image(
                    parent.file_path,
                    tt1_dir=path,
                    reference_frequency_hz=(
                        reference_frequency_hz or parent.descriptor.reference_frequency_hz
                    ),
                    name=parent.descriptor.name,
                )
            else:
                desc = load_continuum_i_alpha(
                    parent.file_path,
                    path,
                    reference_frequency_hz=reference_frequency_hz or 1.4e9,
                    name=parent.descriptor.name,
                )
            parent_owned = (
                _path_bytes(parent.file_path) if parent.file_path.parent == bucket.root_dir else 0
            )
            size = parent_owned + path_bytes
            self._check_size(bucket, [size], replacing=[parent.model_id])
            if parent.alpha_path and parent.alpha_path.parent == bucket.root_dir:
                _remove_owned_path(parent.alpha_path)
            parent.storage_bytes = size
            parent.descriptor = desc
            parent.alpha_path = path
            return bucket.session_id, parent

        desc = _load_by_kind(path, kind, display_name, reference_frequency_hz)
        # Transparently pair companion spectral-index maps (alpha FITS or CASA .tt1) with a
        # matching Stokes I / CASA .tt0 model already in the session — in either upload order.
        if kind == "auto" and desc.spatial_shape is not None:
            if desc.kind == "alpha":
                target = next(
                    (
                        m
                        for m in reversed(list(bucket.models.values()))
                        if not m.descriptor.demo
                        and m.descriptor.kind == "static_stokes_maps"
                        and m.file_path is not None
                        and m.descriptor.alpha is None
                        and m.descriptor.spatial_shape == desc.spatial_shape
                    ),
                    None,
                )
                if target is not None:
                    return self._register_path(
                        bucket,
                        model_id=model_id,
                        path=path,
                        display_name=display_name,
                        kind=kind,
                        reference_frequency_hz=reference_frequency_hz,
                        attach_to_model_id=target.model_id,
                    )
            elif desc.kind == "casa_taylor_terms" and _is_tt1_name(display_name):
                target = next(
                    (
                        m
                        for m in reversed(list(bucket.models.values()))
                        if not m.descriptor.demo
                        and m.descriptor.kind == "casa_taylor_terms"
                        and m.file_path is not None
                        and m.descriptor.alpha is None
                        and m.descriptor.spatial_shape == desc.spatial_shape
                    ),
                    None,
                )
                if target is not None:
                    return self._register_path(
                        bucket,
                        model_id=model_id,
                        path=path,
                        display_name=display_name,
                        kind=kind,
                        reference_frequency_hz=reference_frequency_hz,
                        attach_to_model_id=target.model_id,
                    )
            elif desc.kind == "static_stokes_maps":
                orphan_alpha = next(
                    (
                        m
                        for m in reversed(list(bucket.models.values()))
                        if not m.descriptor.demo
                        and m.descriptor.kind == "alpha"
                        and m.file_path is not None
                        and m.descriptor.spatial_shape == desc.spatial_shape
                    ),
                    None,
                )
                if orphan_alpha is not None and orphan_alpha.file_path is not None:
                    paired = load_continuum_i_alpha(
                        path,
                        orphan_alpha.file_path,
                        reference_frequency_hz=reference_frequency_hz
                        or desc.reference_frequency_hz
                        or 1.4e9,
                        name=desc.name,
                    )
                    alpha_owned = (
                        _path_bytes(orphan_alpha.file_path)
                        if orphan_alpha.file_path.parent == bucket.root_dir
                        else 0
                    )
                    size = path_bytes + alpha_owned
                    self._check_size(bucket, [size], replacing=[orphan_alpha.model_id])
                    bucket.models.pop(orphan_alpha.model_id, None)
                    entry = StoredModel(
                        storage_bytes=size,
                        session_dir=bucket.root_dir,
                        model_id=model_id,
                        descriptor=paired,
                        enabled=True,
                        color_index=orphan_alpha.color_index,
                        file_path=path,
                        alpha_path=orphan_alpha.file_path,
                    )
                    bucket.models[model_id] = entry
                    return bucket.session_id, entry

        self._check_size(bucket, [path_bytes])
        color = bucket.next_color % 6
        bucket.next_color += 1
        entry = StoredModel(
            storage_bytes=path_bytes,
            session_dir=bucket.root_dir,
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
        desc = build_inline_catalogue(
            sources,
            center_ra_deg=center_ra_deg,
            center_dec_deg=center_dec_deg,
            name=name,
        )
        raw_sources = [s.model_dump() for s in sources]
        with self._lock:
            bucket = self.get_or_create(session_id)
            size = _descriptor_bytes(desc) + len(json.dumps(raw_sources).encode())
            self._check_size(bucket, [size], replacing=[model_id])
            if model_id and model_id in bucket.models:
                entry = bucket.models[model_id]
                if entry.inline_sources is None:
                    raise ValueError("Only inline catalogues can be edited with the builder")
                entry.descriptor = desc
                entry.storage_bytes = size
                entry.inline_sources = raw_sources
                return bucket.session_id, entry
            mid = model_id or f"inline_{uuid.uuid4().hex[:8]}"
            color = bucket.next_color % 6
            bucket.next_color += 1
            entry = StoredModel(
                storage_bytes=size,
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
                    _remove_owned_path(p)

    def selected_entries(
        self, session_id: str | None, model_ids: list[str] | None
    ) -> list[StoredModel]:
        with self._lock:
            bucket = self.get(session_id)
            if bucket is None:
                return []
            ids = bucket.models if model_ids is None else model_ids
            return [
                bucket.models[mid]
                for mid in ids
                if mid in bucket.models and bucket.models[mid].enabled
            ]

    def resolve_models(self, session_id, model_ids=None) -> tuple[SkyModelDescriptor, ...]:
        return tuple(entry.descriptor for entry in self.selected_entries(session_id, model_ids))


def _path_bytes(path: Path) -> int:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return path.stat().st_size


def _remove_owned_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def _descriptor_bytes(desc):
    if desc.sources:
        return len(json.dumps(desc.catalogue_json()).encode())
    size = desc.data.nbytes if desc.data is not None else 0
    return size + (desc.alpha.data.nbytes if desc.alpha is not None else 0)


def _is_safe_id(value: str) -> bool:
    return 1 <= len(value) <= 64 and all(c.isalnum() or c in "-_" for c in value)


def _is_tt1_name(name: str) -> bool:
    low = name.strip().lower().rstrip("/")
    return low.endswith((".tt1", "_tt1", "-tt1"))


def _is_alpha_filename(name: str) -> bool:
    low = name.lower()
    return any(
        tok in low for tok in ("alpha", "spidx", "sp_idx", "spectral_index", "spectral-index")
    )


def _load_by_kind(
    path: Path,
    kind: str,
    name: str,
    reference_frequency_hz: float | None,
) -> SkyModelDescriptor:
    if path.is_dir() or kind == "casa_taylor_terms":
        return load_casa_image(path, reference_frequency_hz=reference_frequency_hz, name=name)
    if name == "table.dat" or name.startswith("table.f"):
        raise ValueError(
            f"{name!r} is an internal file of a CASA image directory — drop the whole .model "
            "folder, use 'browse folder', or paste the folder path."
        )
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
    bunit = str(header.get("BUNIT", "")).strip().lower()
    if kind == "auto" and bunit in {"", "1", "dimensionless", "none"} and _is_alpha_filename(name):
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
