"""Isolated per-session temporary storage for uploaded and inline sky models."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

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
    move_model_to_center,
)
from ..models.loaders import DEFAULT_FITS_MAX_BYTES, FITSByteLimitError

logger = logging.getLogger(__name__)


class SessionLimitError(ValueError):
    """The requested addition exceeds a configured storage limit."""


class SessionGoneError(Exception):
    """A request names a session, or sky models in it, that this server does not have."""

    def __init__(self, missing: Iterable[str] = ()) -> None:
        self.missing = tuple(missing)
        super().__init__(
            f"These sky models are not on the server: {', '.join(self.missing)}. Load them again."
            if self.missing
            else "This session has ended on the server (it was idle too long, or the server was "
            "restarted), so its sky models are gone. Load them again in a new session."
        )


@contextmanager
def _reading(path: Path, name: str) -> Iterator[None]:
    """Turn every error a damaged or unsupported file can cause into one readable ValueError."""
    try:
        yield
    except FITSByteLimitError as exc:
        raise SessionLimitError(str(exc)) from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"{name} is not UTF-8 text.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} is not valid JSON: {exc}") from exc
    except ValueError as exc:
        if str(path) not in str(exc):
            raise
        # The user knows the file by its name, not by the server's temporary path.
        raise ValueError(str(exc).replace(str(path), name)) from exc
    except (PermissionError, FileNotFoundError, MemoryError):
        raise
    except Exception as exc:  # astropy, zlib and numpy raise many different types here
        logger.info("Cannot read sky model %s", name, exc_info=True)
        raise ValueError(
            f"{name} cannot be read: it is damaged, incomplete or not a supported format. "
            "Load a FITS image or cube, a CASA image folder, or a JSON, CSV, TSV, TXT or "
            "VOTable catalogue."
        ) from exc


def _upload_name(path: Path) -> str:
    """The user's name for a stored file, without the model ID that add_uploaded_file prepends."""
    return re.sub(r"^[0-9a-f]{12}_", "", path.name)


def _stored_name(name: str, max_bytes: int = 200) -> str:
    """Shorten a file name that file systems would reject (most allow 255 bytes)."""
    if len(name.encode()) <= max_bytes:
        return name
    suffix = Path(name).suffix[:16]
    room = max_bytes - len(suffix.encode())
    return name.encode()[:room].decode(errors="ignore") + suffix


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
    original_descriptor: SkyModelDescriptor | None = None
    moved_center_deg: tuple[float, float] | None = None
    #: Builder catalogues: the centre their source offsets were built around (RA, Dec deg).
    build_center_deg: tuple[float, float] | None = None
    #: Synthetic background: the exact generator inputs, so a saved session can regenerate it.
    background_recipe: dict | None = None

    @property
    def is_moved(self) -> bool:
        return self.moved_center_deg is not None

    @property
    def origin(self) -> str:
        """Where the model came from: demo, builder, background, upload, local or other."""
        if self.descriptor.demo:
            return "demo"
        if self.inline_sources is not None:
            return "builder"
        if self.background_recipe is not None or self.model_id == "synthetic_background":
            return "background"
        if self.file_path is not None:
            owned = self.session_dir is not None and self.file_path.parent == self.session_dir
            return "upload" if owned else "local"
        return "other"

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
    active_ops: int = 0


class SessionStore:
    """Thread-safe, per-session isolated store with TTL cleanup and upload size caps.

    Designed with zero cross-session shared mutable state so the same FastAPI app
    works both locally and behind a multi-user reverse proxy on espSRC.

    With ``ttl_seconds=None`` sessions never expire. They then share the storage of two full
    sessions, and the least recently used ones make room for new models.
    """

    def __init__(
        self,
        *,
        max_upload_bytes: int = 256 * 1024 * 1024,
        max_session_bytes: int | None = None,
        max_sessions: int = 64,
        ttl_seconds: float | None = 3600.0,
        allow_local_paths: bool = False,
        base_dir: Path | None = None,
    ) -> None:
        self.max_upload_bytes = int(max_upload_bytes)
        if max_session_bytes is None:
            default_session = 2 * self.max_upload_bytes
            self.max_session_bytes = (
                max(default_session, DEFAULT_FITS_MAX_BYTES)
                if allow_local_paths
                else default_session
            )
        else:
            self.max_session_bytes = max_session_bytes
        self.max_sessions = max_sessions
        if min(self.max_upload_bytes, self.max_session_bytes, self.max_sessions) < 1:
            raise ValueError("Session limits must be positive")
        self.ttl_seconds = None if ttl_seconds is None else float(ttl_seconds)
        self.allow_local_paths = bool(allow_local_paths)
        self._owns_base = base_dir is None
        self._owner_lock_fd: int | None = None
        if base_dir is None:
            _sweep_orphan_temp_dirs(max_age_s=max((self.ttl_seconds or 0.0) * 2.0, 7200.0))
        self._base_dir = (
            Path(base_dir)
            if base_dir is not None
            else Path(tempfile.mkdtemp(prefix="skasim_planner_sessions_"))
        )
        self._base_dir.mkdir(parents=True, exist_ok=True)
        if self._owns_base and fcntl is not None:
            try:
                lock_path = self._base_dir / ".owner.lock"
                fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.write(fd, f"{os.getpid()}\n".encode("ascii"))
                self._owner_lock_fd = fd
            except OSError:
                if self._owner_lock_fd is not None:
                    os.close(self._owner_lock_fd)
                    self._owner_lock_fd = None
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
            if self._owner_lock_fd is not None:
                try:
                    os.close(self._owner_lock_fd)
                except OSError:
                    pass
                self._owner_lock_fd = None

    def cleanup_expired(self) -> int:
        """Remove expired sessions and return how many were purged."""
        if self.ttl_seconds is None:
            return 0
        now = time.monotonic()
        with self._lock:
            expired = [
                bucket
                for bucket in self._sessions.values()
                if bucket.active_ops == 0 and now - bucket.last_access > self.ttl_seconds
            ]
            for bucket in expired:
                self._drop(bucket)
        return len(expired)

    def _drop(self, bucket: SessionBucket) -> None:
        """Forget a session and delete its files."""
        self._sessions.pop(bucket.session_id, None)
        shutil.rmtree(bucket.root_dir, ignore_errors=True)

    def get_or_create(self, session_id: str | None = None) -> SessionBucket:
        """The named session, or a new one when no ID is given.

        IDs are always issued here. An unknown one is refused instead of being replaced by an
        empty session, in which the caller's other models would be missing without a word.
        """
        with self._lock:
            if session_id:
                return self._named(session_id)
            self.cleanup_expired()
            sid = uuid.uuid4().hex
            if len(self._sessions) >= self.max_sessions:
                evictable = [b for b in self._sessions.values() if b.active_ops == 0]
                if not evictable:
                    raise SessionLimitError(
                        "Maximum concurrent active session uploads reached; retry shortly."
                    )
                self._drop(min(evictable, key=lambda item: item.last_access))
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

    def _named(self, session_id: str | None) -> SessionBucket:
        bucket = self.get(session_id)
        if bucket is None:
            raise SessionGoneError
        return bucket

    def list_models(self, session_id: str | None) -> list[StoredModel]:
        with self._lock:
            bucket = self.get(session_id)
            return list(bucket.models.values()) if bucket is not None else []

    def drop(self, session_id: str | None) -> None:
        """Forget a session that another one replaces."""
        with self._lock:
            bucket = self._sessions.get(session_id or "")
            if bucket is not None and bucket.active_ops == 0:
                self._drop(bucket)

    def _check_size(self, bucket, entries, *, replacing=()):
        used = sum(m.storage_bytes for mid, m in bucket.models.items() if mid not in replacing)
        used += sum(entries)
        if used > self.max_session_bytes:
            raise SessionLimitError("Models exceed the session storage limit.")
        if self.ttl_seconds is not None:
            return
        # Sessions that never expire: drop the least recently used beyond two full sessions.
        others = [b for b in self._sessions.values() if b is not bucket]
        for other in sorted(others, key=lambda b: b.last_access, reverse=True):
            used += sum(m.storage_bytes for m in other.models.values())
            if used > 2 * self.max_session_bytes and other.active_ops == 0:
                self._drop(other)

    def load_demos(
        self,
        session_id: str | None = None,
        *,
        center_ra_deg: float = 150.0,
        center_dec_deg: float = -30.0,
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
        safe_name = Path(filename or "upload.dat").name
        model_id = uuid.uuid4().hex[:12]
        with self._lock:
            bucket = self.get_or_create(session_id)
            if attach_to_model_id is None:
                self._check_size(bucket, [len(content)])
            bucket.active_ops += 1
            sid = bucket.session_id
            dest = bucket.root_dir / f"{model_id}_{_stored_name(safe_name)}"
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            eff_attach, preloaded, paired_desc = self._prepare_registration_unlocked(
                sid,
                dest,
                safe_name,
                kind,
                reference_frequency_hz,
                attach_to_model_id,
            )
            with self._lock:
                live = self._sessions.get(sid)
                if live is not bucket:
                    raise SessionLimitError("Session was closed during upload; retry.")
                bucket.last_access = time.monotonic()
                return self._register_path(
                    bucket,
                    model_id=model_id,
                    path=dest,
                    display_name=safe_name,
                    kind=kind,
                    reference_frequency_hz=reference_frequency_hz,
                    attach_to_model_id=eff_attach,
                    preloaded_desc=preloaded,
                    preloaded_paired=paired_desc,
                )
        except Exception:
            dest.unlink(missing_ok=True)
            raise
        finally:
            with self._lock:
                bucket.active_ops = max(0, bucket.active_ops - 1)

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

        model_id = uuid.uuid4().hex[:12]
        safe_dir = Path(dir_name).name or "uploaded.model"
        with self._lock:
            bucket = self.get_or_create(session_id)
            if attach_to_model_id is None:
                self._check_size(bucket, [total_bytes])
            bucket.active_ops += 1
            sid = bucket.session_id
            dest_dir = bucket.root_dir / f"{model_id}_{_stored_name(safe_dir)}"
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            for parts, data in normalized:
                sub_parts = parts[1:] if strip_first else parts
                target = dest_dir.joinpath(*sub_parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            eff_attach, preloaded, paired_desc = self._prepare_registration_unlocked(
                sid,
                dest_dir,
                safe_dir,
                kind,
                reference_frequency_hz,
                attach_to_model_id,
            )
            with self._lock:
                live = self._sessions.get(sid)
                if live is not bucket:
                    raise SessionLimitError("Session was closed during upload; retry.")
                bucket.last_access = time.monotonic()
                return self._register_path(
                    bucket,
                    model_id=model_id,
                    path=dest_dir,
                    display_name=safe_dir,
                    kind=kind,
                    reference_frequency_hz=reference_frequency_hz,
                    attach_to_model_id=eff_attach,
                    preloaded_desc=preloaded,
                    preloaded_paired=paired_desc,
                )
        except Exception:
            shutil.rmtree(dest_dir, ignore_errors=True)
            raise
        finally:
            with self._lock:
                bucket.active_ops = max(0, bucket.active_ops - 1)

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
        model_id = uuid.uuid4().hex[:12]
        with self._lock:
            bucket = self.get_or_create(session_id)
            bucket.active_ops += 1
            sid = bucket.session_id
        try:
            eff_attach, preloaded, paired_desc = self._prepare_registration_unlocked(
                sid,
                path,
                path.name,
                kind,
                reference_frequency_hz,
                attach_to_model_id,
            )
            with self._lock:
                live = self._sessions.get(sid)
                if live is not bucket:
                    raise SessionLimitError("Session was closed during load; retry.")
                bucket.last_access = time.monotonic()
                return self._register_path(
                    bucket,
                    model_id=model_id,
                    path=path,
                    display_name=path.name,
                    kind=kind,
                    reference_frequency_hz=reference_frequency_hz,
                    attach_to_model_id=eff_attach,
                    preloaded_desc=preloaded,
                    preloaded_paired=paired_desc,
                )
        finally:
            with self._lock:
                bucket.active_ops = max(0, bucket.active_ops - 1)

    def _decode_companion_unlocked(
        self,
        parent_path: Path,
        parent_kind: str,
        parent_ref_freq: float | None,
        parent_name: str,
        alpha_or_tt1_path: Path,
        reference_frequency_hz: float | None,
    ) -> SkyModelDescriptor:
        with _reading(alpha_or_tt1_path, _upload_name(alpha_or_tt1_path)):
            if parent_kind == "casa_taylor_terms" or is_casa_image_dir(parent_path):
                return load_casa_image(
                    parent_path,
                    tt1_dir=alpha_or_tt1_path,
                    reference_frequency_hz=reference_frequency_hz or parent_ref_freq,
                    name=parent_name,
                )
            return load_continuum_i_alpha(
                parent_path,
                alpha_or_tt1_path,
                reference_frequency_hz=reference_frequency_hz or parent_ref_freq or 1.4e9,
                name=parent_name,
                max_bytes=self.max_session_bytes,
            )

    def _prepare_registration_unlocked(
        self,
        sid: str,
        path: Path,
        display_name: str,
        kind: str,
        reference_frequency_hz: float | None,
        attach_to_model_id: str | None,
    ) -> tuple[str | None, SkyModelDescriptor | None, tuple[str, SkyModelDescriptor] | None]:
        """Decode primary and companion/auto-paired FITS/CASA payloads outside `self._lock`."""
        from ..models.loaders import _matching_celestial_wcs

        if attach_to_model_id is not None:
            with self._lock:
                bucket = self._sessions.get(sid)
                parent = bucket.models.get(attach_to_model_id) if bucket else None
                if parent is None or parent.file_path is None:
                    raise KeyError(
                        f"Cannot attach companion map: target model {attach_to_model_id!r} "
                        "not found."
                    )
                p_path = parent.file_path
                p_kind = parent.descriptor.kind
                p_ref = parent.descriptor.reference_frequency_hz
                p_name = parent.descriptor.name
            paired = self._decode_companion_unlocked(
                p_path, p_kind, p_ref, p_name, path, reference_frequency_hz
            )
            return attach_to_model_id, None, (attach_to_model_id, paired)

        desc = _load_by_kind(
            path,
            kind,
            display_name,
            reference_frequency_hz,
            max_bytes=self.max_session_bytes,
        )
        if kind == "auto" and desc.spatial_shape is not None and desc.wcs is not None:
            with self._lock:
                bucket = self._sessions.get(sid)
                snapshot = list(reversed(list(bucket.models.values()))) if bucket else []
            if desc.kind == "alpha":
                cands = [
                    m
                    for m in snapshot
                    if not m.descriptor.demo
                    and (base := m.original_descriptor or m.descriptor).kind == "static_stokes_maps"
                    and m.file_path is not None
                    and base.alpha is None
                    and base.spatial_shape == desc.spatial_shape
                    and base.wcs is not None
                    and _matching_celestial_wcs(base.wcs, desc.wcs)
                ]
                if len(cands) == 1 and cands[0].file_path is not None:
                    t = cands[0]
                    assert t.file_path is not None
                    paired = self._decode_companion_unlocked(
                        t.file_path,
                        t.descriptor.kind,
                        t.descriptor.reference_frequency_hz,
                        t.descriptor.name,
                        path,
                        reference_frequency_hz,
                    )
                    return t.model_id, desc, (t.model_id, paired)
            elif desc.kind == "casa_taylor_terms" and _is_tt1_name(display_name):
                cands = [
                    m
                    for m in snapshot
                    if not m.descriptor.demo
                    and (base := m.original_descriptor or m.descriptor).kind == "casa_taylor_terms"
                    and m.file_path is not None
                    and base.alpha is None
                    and base.spatial_shape == desc.spatial_shape
                    and base.wcs is not None
                    and _matching_celestial_wcs(base.wcs, desc.wcs)
                ]
                if len(cands) == 1 and cands[0].file_path is not None:
                    t = cands[0]
                    assert t.file_path is not None
                    paired = self._decode_companion_unlocked(
                        t.file_path,
                        t.descriptor.kind,
                        t.descriptor.reference_frequency_hz,
                        t.descriptor.name,
                        path,
                        reference_frequency_hz,
                    )
                    return t.model_id, desc, (t.model_id, paired)
            elif desc.kind == "static_stokes_maps":
                cands = [
                    m
                    for m in snapshot
                    if not m.descriptor.demo
                    and (base := m.original_descriptor or m.descriptor).kind == "alpha"
                    and m.file_path is not None
                    and base.spatial_shape == desc.spatial_shape
                    and base.wcs is not None
                    and _matching_celestial_wcs(base.wcs, desc.wcs)
                ]
                if len(cands) == 1 and cands[0].file_path is not None:
                    orphan = cands[0]
                    assert orphan.file_path is not None
                    paired = self._decode_companion_unlocked(
                        path,
                        desc.kind,
                        desc.reference_frequency_hz,
                        desc.name,
                        orphan.file_path,
                        reference_frequency_hz,
                    )
                    return None, desc, (orphan.model_id, paired)
        return None, desc, None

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
        preloaded_desc: SkyModelDescriptor | None = None,
        preloaded_paired: tuple[str, SkyModelDescriptor] | None = None,
    ) -> tuple[str, StoredModel]:
        from ..models.loaders import FITSByteLimitError, _matching_celestial_wcs

        owned = path.parent == bucket.root_dir
        path_bytes = _path_bytes(path) if owned else 0
        if attach_to_model_id is not None:
            parent = bucket.models.get(attach_to_model_id)
            if parent is None or parent.file_path is None:
                raise KeyError(
                    f"Cannot attach companion map: target model {attach_to_model_id!r} not found."
                )
            if preloaded_paired is not None and preloaded_paired[0] == attach_to_model_id:
                desc = preloaded_paired[1]
            else:
                try:
                    if parent.descriptor.kind == "casa_taylor_terms" or is_casa_image_dir(
                        parent.file_path
                    ):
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
                            max_bytes=self.max_session_bytes,
                        )
                except FITSByteLimitError as exc:
                    raise SessionLimitError(str(exc)) from exc
            parent_owned = (
                _path_bytes(parent.file_path) if parent.file_path.parent == bucket.root_dir else 0
            )
            mem_bytes = _descriptor_bytes(desc) if desc.data is not None else 0
            size = max(parent_owned + path_bytes, mem_bytes)
            self._check_size(bucket, [size], replacing=[parent.model_id])
            if parent.alpha_path and parent.alpha_path.parent == bucket.root_dir:
                _remove_owned_path(parent.alpha_path)
            parent.storage_bytes = size
            if parent.moved_center_deg is not None:
                parent.original_descriptor = desc
                parent.descriptor = move_model_to_center(desc, *parent.moved_center_deg)
            else:
                parent.descriptor = desc
            parent.alpha_path = path
            return bucket.session_id, parent

        desc = (
            preloaded_desc
            if preloaded_desc is not None
            else _load_by_kind(
                path,
                kind,
                display_name,
                reference_frequency_hz,
                max_bytes=self.max_session_bytes,
            )
        )
        # Transparently pair companion spectral-index maps (alpha FITS or CASA .tt1) with an
        # unambiguous matching Stokes I / CASA .tt0 model (same shape & celestial WCS).
        if kind == "auto" and desc.spatial_shape is not None and desc.wcs is not None:
            if desc.kind == "alpha":
                candidates = [
                    m
                    for m in reversed(list(bucket.models.values()))
                    if not m.descriptor.demo
                    and (base := m.original_descriptor or m.descriptor).kind == "static_stokes_maps"
                    and m.file_path is not None
                    and base.alpha is None
                    and base.spatial_shape == desc.spatial_shape
                    and base.wcs is not None
                    and _matching_celestial_wcs(base.wcs, desc.wcs)
                ]
                if len(candidates) == 1:
                    return self._register_path(
                        bucket,
                        model_id=model_id,
                        path=path,
                        display_name=display_name,
                        kind=kind,
                        reference_frequency_hz=reference_frequency_hz,
                        attach_to_model_id=candidates[0].model_id,
                    )
            elif desc.kind == "casa_taylor_terms" and _is_tt1_name(display_name):
                candidates = [
                    m
                    for m in reversed(list(bucket.models.values()))
                    if not m.descriptor.demo
                    and (base := m.original_descriptor or m.descriptor).kind == "casa_taylor_terms"
                    and m.file_path is not None
                    and base.alpha is None
                    and base.spatial_shape == desc.spatial_shape
                    and base.wcs is not None
                    and _matching_celestial_wcs(base.wcs, desc.wcs)
                ]
                if len(candidates) == 1:
                    return self._register_path(
                        bucket,
                        model_id=model_id,
                        path=path,
                        display_name=display_name,
                        kind=kind,
                        reference_frequency_hz=reference_frequency_hz,
                        attach_to_model_id=candidates[0].model_id,
                    )
            elif desc.kind == "static_stokes_maps":
                candidates = [
                    m
                    for m in reversed(list(bucket.models.values()))
                    if not m.descriptor.demo
                    and (base := m.original_descriptor or m.descriptor).kind == "alpha"
                    and m.file_path is not None
                    and base.spatial_shape == desc.spatial_shape
                    and base.wcs is not None
                    and _matching_celestial_wcs(base.wcs, desc.wcs)
                ]
                if len(candidates) == 1 and candidates[0].file_path is not None:
                    orphan_alpha = candidates[0]
                    assert orphan_alpha.file_path is not None
                    if (
                        preloaded_paired is not None
                        and preloaded_paired[0] == orphan_alpha.model_id
                    ):
                        paired = preloaded_paired[1]
                    else:
                        try:
                            paired = load_continuum_i_alpha(
                                path,
                                orphan_alpha.file_path,
                                reference_frequency_hz=reference_frequency_hz
                                or desc.reference_frequency_hz
                                or 1.4e9,
                                name=desc.name,
                                max_bytes=self.max_session_bytes,
                            )
                        except FITSByteLimitError as exc:
                            raise SessionLimitError(str(exc)) from exc
                    alpha_owned = (
                        _path_bytes(orphan_alpha.file_path)
                        if orphan_alpha.file_path.parent == bucket.root_dir
                        else 0
                    )
                    mem_bytes = _descriptor_bytes(paired) if paired.data is not None else 0
                    size = max(path_bytes + alpha_owned, mem_bytes)
                    self._check_size(bucket, [size], replacing=[orphan_alpha.model_id])
                    bucket.models.pop(orphan_alpha.model_id, None)
                    entry = StoredModel(
                        storage_bytes=size,
                        session_dir=bucket.root_dir,
                        model_id=model_id,
                        descriptor=(
                            move_model_to_center(paired, *orphan_alpha.moved_center_deg)
                            if orphan_alpha.moved_center_deg is not None
                            else paired
                        ),
                        enabled=True,
                        color_index=orphan_alpha.color_index,
                        file_path=path,
                        alpha_path=orphan_alpha.file_path,
                        original_descriptor=(
                            paired if orphan_alpha.moved_center_deg is not None else None
                        ),
                        moved_center_deg=orphan_alpha.moved_center_deg,
                    )
                    bucket.models[model_id] = entry
                    return bucket.session_id, entry

        effective_bytes = max(path_bytes, _descriptor_bytes(desc) if desc.data is not None else 0)
        self._check_size(bucket, [effective_bytes])
        color = bucket.next_color % 6
        bucket.next_color += 1
        entry = StoredModel(
            storage_bytes=effective_bytes,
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
                entry.build_center_deg = (float(center_ra_deg), float(center_dec_deg))
                entry.original_descriptor = None
                entry.moved_center_deg = None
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
                build_center_deg=(float(center_ra_deg), float(center_dec_deg)),
            )
            bucket.models[mid] = entry
            return bucket.session_id, entry

    def upsert_background_catalogue(
        self,
        session_id: str | None,
        *,
        descriptor: SkyModelDescriptor,
        model_id: str = "synthetic_background",
        recipe: dict | None = None,
    ) -> tuple[str, StoredModel]:
        with self._lock:
            bucket = self.get_or_create(session_id)
            size = _descriptor_bytes(descriptor)
            replacing = [model_id] if model_id in bucket.models else []
            self._check_size(bucket, [size], replacing=replacing)
            existing = bucket.models.get(model_id)
            if existing is not None:
                existing.descriptor = descriptor
                existing.storage_bytes = size
                existing.background_recipe = recipe
                existing.enabled = True
                existing.original_descriptor = None
                existing.moved_center_deg = None
                return bucket.session_id, existing
            color = bucket.next_color % 6
            bucket.next_color += 1
            entry = StoredModel(
                model_id=model_id,
                descriptor=descriptor,
                storage_bytes=size,
                enabled=True,
                color_index=color,
                background_recipe=recipe,
            )
            bucket.models[model_id] = entry
            return bucket.session_id, entry

    def clear_background_catalogue(
        self,
        session_id: str | None,
        *,
        model_id: str = "synthetic_background",
    ) -> str:
        with self._lock:
            bucket = self.get_or_create(session_id)
            bucket.models.pop(model_id, None)
            return bucket.session_id

    def set_enabled(self, session_id: str, model_id: str, enabled: bool) -> StoredModel:
        with self._lock:
            bucket = self._named(session_id)
            if model_id not in bucket.models:
                raise KeyError(f"Model {model_id!r} not found.")
            entry = bucket.models[model_id]
            entry.enabled = bool(enabled)
            return entry

    def move_model(
        self,
        session_id: str,
        model_id: str,
        *,
        target_ra_deg: float,
        target_dec_deg: float,
    ) -> StoredModel:
        ra_norm = float(target_ra_deg % 360.0)
        if ra_norm >= 360.0:
            ra_norm = 0.0
        while True:
            with self._lock:
                bucket = self._named(session_id)
                if model_id not in bucket.models:
                    raise KeyError(f"Model {model_id!r} not found.")
                entry = bucket.models[model_id]
                base = entry.original_descriptor or entry.descriptor
            # The per-source / WCS work runs outside the store-wide lock.
            moved = move_model_to_center(base, target_ra_deg, target_dec_deg)
            with self._lock:
                bucket = self._named(session_id)
                if bucket.models.get(model_id) is not entry:
                    raise KeyError(f"Model {model_id!r} not found.")
                if (entry.original_descriptor or entry.descriptor) is not base:
                    continue  # replaced concurrently (e.g. alpha attached): redo from the new base
                entry.original_descriptor = base
                entry.descriptor = moved
                entry.moved_center_deg = (ra_norm, float(target_dec_deg))
                return entry

    def restore_model(self, session_id: str, model_id: str) -> StoredModel:
        with self._lock:
            bucket = self._named(session_id)
            if model_id not in bucket.models:
                raise KeyError(f"Model {model_id!r} not found.")
            entry = bucket.models[model_id]
            if entry.original_descriptor is not None:
                entry.descriptor = entry.original_descriptor
            entry.original_descriptor = None
            entry.moved_center_deg = None
            return entry

    def delete_model(self, session_id: str, model_id: str) -> None:
        with self._lock:
            bucket = self._named(session_id)
            if model_id not in bucket.models:
                raise KeyError(f"Model {model_id!r} not found.")
            entry = bucket.models.pop(model_id)
            for p in (entry.file_path, entry.alpha_path):
                if p is not None and p.parent == bucket.root_dir:
                    _remove_owned_path(p)

    def selected_entries(
        self, session_id: str | None, model_ids: list[str] | None
    ) -> list[StoredModel]:
        """The enabled models that a request names (by default all of its session).

        Raises SessionGoneError when the session or one of the models is missing: leaving it out
        would give results for another sky than the one the caller asked about.
        """
        if not (session_id if model_ids is None else model_ids):
            return []  # nothing is named
        with self._lock:
            models = self._named(session_id).models
            ids = models if model_ids is None else model_ids
            if missing := [mid for mid in ids if mid not in models]:
                raise SessionGoneError(missing)
            return [models[mid] for mid in ids if models[mid].enabled]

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
    if desc.alpha is not None and desc.alpha.data is not None:
        size += desc.alpha.data.nbytes
    if getattr(desc, "tt1_data", None) is not None:
        size += desc.tt1_data.nbytes
    return size


def _is_tt1_name(name: str) -> bool:
    low = name.strip().lower().rstrip("/")
    return low.endswith((".tt1", "_tt1", "-tt1"))


def _is_alpha_filename(name: str) -> bool:
    low = name.lower()
    return any(
        tok in low for tok in ("alpha", "spidx", "sp_idx", "spectral_index", "spectral-index")
    )


def _sweep_orphan_temp_dirs(*, max_age_s: float) -> None:
    tmp_root = Path(tempfile.gettempdir())
    now = time.time()
    uid = os.getuid() if hasattr(os, "getuid") else None
    try:
        for child in tmp_root.glob("skasim_planner_sessions_*"):
            if not child.is_dir() or child.is_symlink():
                continue
            try:
                st = child.stat()
            except OSError:
                continue
            if uid is not None and st.st_uid != uid:
                continue
            if now - st.st_mtime <= max_age_s:
                continue
            if fcntl is None:
                continue
            lock_fd: int | None = None
            try:
                lock_fd = os.open(str(child / ".owner.lock"), os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # Lock acquired -> no live SessionStore process owns this directory.
                shutil.rmtree(child, ignore_errors=True)
            except OSError:
                # Active server holds the exclusive flock -> leave untouched!
                continue
            finally:
                if lock_fd is not None:
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass
    except OSError:
        pass


def _load_by_kind(
    path: Path,
    kind: str,
    name: str,
    reference_frequency_hz: float | None,
    *,
    max_bytes: int | None = DEFAULT_FITS_MAX_BYTES,
) -> SkyModelDescriptor:
    from ..models.loaders import _first_image_hdu

    with _reading(path, name):
        if path.is_dir() or kind == "casa_taylor_terms":
            return load_casa_image(path, reference_frequency_hz=reference_frequency_hz, name=name)
        if re.fullmatch(r"table\.(dat|info|lock|f\d+(_TSM\d+)?)", name):
            raise ValueError(
                f"{name!r} is an internal file of a CASA image directory — drop the whole .model "
                "folder, use 'browse folder', or paste the folder path."
            )
        suffix = path.suffix.lower()
        if kind == "catalogue" or (
            kind == "auto"
            and suffix in {".json", ".csv", ".txt", ".tsv", ".vot", ".votable", ".xml"}
        ):
            return load_catalogue(path, name=name)
        if kind == "spectral_cube":
            return load_spectral_cube(path, name=name, max_bytes=max_bytes)
        if kind == "alpha":
            return load_alpha_fits(path, name=name, max_bytes=max_bytes)
        if kind == "static_stokes_maps":
            return load_stokes_i_fits(path, name=name, max_bytes=max_bytes)
        # Auto-detect FITS dimensionality: >=3 non-degenerate axes with spectral axis -> cube.
        from astropy.io import fits

        with fits.open(path, memmap=False) as hdul:
            try:
                hdu = _first_image_hdu(hdul, max_bytes=max_bytes)
            except FITSByteLimitError:
                raise
            except ValueError as exc:
                raise ValueError(f"No image data found in FITS file {name}.") from exc
            header = hdu.header
            naxis = int(header.get("ZNAXIS", header.get("NAXIS", 0)) or 0)
            has_spectral_axis = any(
                any(
                    tok in str(header.get(f"ZCTYPE{ax}", header.get(f"CTYPE{ax}", ""))).upper()
                    for tok in ("FREQ", "VEL", "VRAD", "VOPT", "FELO", "ZOPT")
                )
                and int(header.get(f"ZNAXIS{ax}", header.get(f"NAXIS{ax}", 1)) or 1) > 1
                for ax in range(3, naxis + 1)
            )
        if has_spectral_axis:
            return load_spectral_cube(path, name=name, max_bytes=max_bytes)
        bunit = str(header.get("BUNIT", "")).strip().lower()
        if (
            kind == "auto"
            and bunit in {"", "1", "dimensionless", "none"}
            and _is_alpha_filename(name)
        ):
            return load_alpha_fits(path, name=name, max_bytes=max_bytes)
        desc = load_stokes_i_fits(path, name=name, max_bytes=max_bytes)
        if reference_frequency_hz is not None and desc.reference_frequency_hz is None:
            return replace(desc, reference_frequency_hz=reference_frequency_hz)
        return desc
