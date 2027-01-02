"""Version-indexed calibration snapshots, meta deck pools, and upstream weight cache.

Implements the staggered engine/game-data version protocol:

- ``snapshots/index.json`` maps each supported ``crforge`` game-data version (e.g. ``16.635.8``,
  ``17.456.261213``) to its active or frozen-cutoff edition.
- Default ``snapshot="auto"`` inspects the local ``crforge`` tables version and resolves the
  matching edition automatically so long training runs on an older version keep working against
  that version's frozen cutoff even after the official leaderboard advances.
- 3-tier resolution: live GitHub Pages (with mirror & ETag) -> ``~/.cache/towerbench/`` ->
  package-bundled ``towerbench/data/fallback_references.json`` (zero bundled weights).
- Reference opponent weights and optional pinned source archives are downloaded directly from
  each author's upstream repository and verified by SHA-256 before loading.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SNAPSHOT_BASE_URLS = (
    "https://ofthevalley.cc/towerbench/snapshots",
    "https://raw.githubusercontent.com/ofthevalley/towerbench/main/snapshots",
)

FALLBACK_MANIFEST_PATH = Path(__file__).resolve().parent / "data" / "fallback_references.json"

SUPPORTED_SCHEMA_VERSION = 1


class SnapshotVersionMismatchError(RuntimeError):
    """Raised when the local ``crforge`` game-data version does not match the requested snapshot."""


class UnsupportedSnapshotSchemaError(RuntimeError):
    """Raised when a fetched snapshot or index requires a newer ``towerbench`` client."""


def _client_version() -> str:
    try:
        from . import __version__
        return str(__version__)
    except Exception:
        return "0.0.0"


def check_schema_compat(
    doc: dict[str, Any],
    *,
    label: str = "Snapshot",
    client_version: str | None = None,
) -> None:
    """Verify ``schema_version`` and optional ``min_client_version`` are supported by this client."""
    sv = doc.get("schema_version")
    if sv is not None:
        try:
            sv_int = int(sv)
        except (TypeError, ValueError):
            sv_int = SUPPORTED_SCHEMA_VERSION
        if sv_int > SUPPORTED_SCHEMA_VERSION:
            cur = client_version or _client_version()
            raise UnsupportedSnapshotSchemaError(
                f"{label} uses schema_version={sv_int}, but this towerbench installation ({cur}) "
                f"supports up to schema_version={SUPPORTED_SCHEMA_VERSION}. "
                f"Please upgrade with: pip install -U towerbench"
            )
    min_cli = doc.get("min_client_version")
    if min_cli:
        cur = client_version or _client_version()
        if _ver_key(cur) < _ver_key(str(min_cli)):
            raise UnsupportedSnapshotSchemaError(
                f"{label} requires towerbench>={min_cli} (installed: {cur}). "
                f"Please upgrade with: pip install -U towerbench"
            )


def _ver_key(ver: str) -> tuple[int, ...]:
    """Parse dotted numeric game-data versions (e.g. ``17.456.261213``) for ordering."""
    nums: list[int] = []
    for part in str(ver).strip().split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    return tuple(nums)


def _major_ver(ver: str) -> int | None:
    key = _ver_key(ver)
    return key[0] if key else None


def validate_snapshot_decks(data: dict[str, Any], tables: str | Path) -> list[str]:
    """Validate that every deck in ``data['decks']`` is supported by local ``crforge`` ``tables``.

    Checks card names, Evolution/Hero forms, and tower troops against ``TableCatalog``.
    Returns a list of error strings (empty when all decks are compatible, or when ``tables``
    is a minimal version-only stub without spell table rows).
    """
    tdir = Path(tables)
    probe = tdir / "spells_characters.json"
    if not probe.exists():
        return []
    try:
        raw = json.loads(probe.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, dict) or "id" not in raw or not isinstance(raw.get("rows"), dict):
        return []

    from .deck import Deck, TableCatalog

    cat = TableCatalog(tdir)
    if not cat.cards:
        return []

    errors: list[str] = []
    for idx, d in enumerate(data.get("decks") or ()):
        label = str(d.get("slug") or d.get("name") or f"deck[{idx}]")
        try:
            dk = Deck.from_dict(d, tables=cat)
            dk.validate(cat, strict_forms=True)
        except Exception as exc:
            errors.append(f"{label}: {exc}")
    return errors


def default_cache_dir() -> Path:
    env = os.environ.get("TOWERBENCH_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "towerbench"
    return Path.home() / ".cache" / "towerbench"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_tables_info(tables: str | Path) -> dict[str, Any]:
    """Read ``game_data`` version and content hash directly from a ``crforge`` tables directory."""
    tdir = Path(tables)
    if not tdir.exists():
        raise FileNotFoundError(f"crforge tables directory not found: {tdir}")
    probe = tdir / "spells_characters.json"
    if not probe.exists():
        candidates = sorted(tdir.glob("*.json"))
        if not candidates:
            raise ValueError(f"no crforge table JSON files found in {tdir}")
        probe = candidates[0]
    data = json.loads(probe.read_text(encoding="utf-8"))
    version = str(data.get("version") or tdir.name)
    return {
        "game_data": version,
        "content_sha": data.get("content_sha"),
        "tables_dir": str(tdir),
    }


def _http_fetch_json(rel_path: str, base_urls: tuple[str, ...], cache_path: Path,
                     timeout_s: float = 5.0) -> dict[str, Any] | None:
    etag_path = cache_path.with_suffix(cache_path.suffix + ".etag")
    cached_etag = etag_path.read_text(encoding="utf-8").strip() if etag_path.exists() else None
    for base in base_urls:
        url = f"{base.rstrip('/')}/{rel_path.lstrip('/')}"
        headers = {"User-Agent": "towerbench-eval"}
        if cached_etag and cache_path.exists():
            headers["If-None-Match"] = cached_etag
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read()
                payload = json.loads(raw.decode("utf-8"))
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".tmp")
                tmp.write_bytes(raw)
                tmp.replace(cache_path)
                new_etag = resp.headers.get("ETag")
                if new_etag:
                    etag_path.write_text(new_etag.strip(), encoding="utf-8")
                return payload
        except urllib.error.HTTPError as err:
            if err.code == 304 and cache_path.exists():
                return json.loads(cache_path.read_text(encoding="utf-8"))
            continue
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            continue
    return None


def _load_bundled_fallback() -> dict[str, Any]:
    if not FALLBACK_MANIFEST_PATH.exists():
        raise FileNotFoundError(f"bundled fallback manifest missing at {FALLBACK_MANIFEST_PATH}")
    return json.loads(FALLBACK_MANIFEST_PATH.read_text(encoding="utf-8"))


def _fetch_or_cache_json(rel_path: str, *, base_urls: tuple[str, ...], cache_dir: Path,
                         offline: bool = False, timeout_s: float = 5.0) -> tuple[dict[str, Any] | None, str]:
    """Return ``(payload, source)`` where source is ``"live"``, ``"cache"``, or ``"missing"``."""
    cache_path = cache_dir / "snapshots" / rel_path.lstrip("/")
    if not offline:
        live = _http_fetch_json(rel_path, base_urls, cache_path, timeout_s=timeout_s)
        if live is not None:
            return live, "live"
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8")), "cache"
        except (OSError, json.JSONDecodeError):
            pass
    return None, "missing"


def load_index(*, base_urls: tuple[str, ...] = DEFAULT_SNAPSHOT_BASE_URLS,
               cache_dir: Path | None = None, offline: bool = False,
               timeout_s: float = 5.0) -> tuple[dict[str, Any], str]:
    """Load ``snapshots/index.json`` with live -> cache -> bundled fallback."""
    cdir = cache_dir or default_cache_dir()
    payload, src = _fetch_or_cache_json(
        "index.json", base_urls=base_urls, cache_dir=cdir, offline=offline, timeout_s=timeout_s,
    )
    if payload is not None:
        check_schema_compat(payload, label="Snapshot index (snapshots/index.json)")
        return payload, src
    fb = _load_bundled_fallback()
    ver = str(fb["game_data"])
    sid = str(fb["snapshot_id"])
    synthetic_index = {
        "schema_version": 1,
        "updated_at": fb.get("published_at"),
        "active_game_data": ver,
        "editions": {
            ver: {
                "status": fb.get("status", "active"),
                "engine_tag": fb.get("engine_tag"),
                "vocabulary_sha256": fb.get("vocabulary_sha256"),
                "latest_snapshot_id": sid,
                "latest_url": f"{ver}/latest.json",
                "meta_pool_url": f"{ver}/meta_pool.json",
                "cutoff_at": fb.get("cutoff_at"),
                "snapshots": [sid],
            }
        },
    }
    return synthetic_index, "bundled"


@dataclass
class ResolvedSnapshot:
    data: dict[str, Any]
    source: str
    frozen_notice: str | None = None
    version_mismatch_warning: str | None = None

    @property
    def snapshot_id(self) -> str:
        return str(self.data["snapshot_id"])

    @property
    def game_data(self) -> str:
        return str(self.data["game_data"])

    @property
    def decks(self) -> list[dict[str, Any]]:
        return list(self.data.get("decks", []))

    @property
    def reference_opponents(self) -> list[dict[str, Any]]:
        return list(self.data.get("reference_opponents", []))

    def reference_by_id(self, ref_id: str) -> dict[str, Any]:
        for r in self.reference_opponents:
            if r["id"] == ref_id:
                return r
        raise KeyError(f"reference opponent {ref_id!r} not found in snapshot {self.snapshot_id}")


_ISO_DATE_RE = re.compile(r"^(20\d{2})-(\d{2})-(\d{2})")
_SNAP_DATE_RE = re.compile(r"(20\d{2})(\d{2})(\d{2})$")


def snapshot_published_date(data: dict[str, Any]) -> date | None:
    """Extract the UTC calendar date when a snapshot was published."""
    pub = str(data.get("published_at") or "").strip()
    m = _ISO_DATE_RE.match(pub)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    sid = str(data.get("snapshot_id") or "").strip()
    m2 = _SNAP_DATE_RE.search(sid)
    if m2:
        try:
            return date(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
        except ValueError:
            pass
    return None


def snapshot_age_days(data: dict[str, Any], *, now: datetime | date | None = None) -> int | None:
    """Return non-negative age in UTC calendar days since ``data`` was published."""
    pub = snapshot_published_date(data)
    if pub is None:
        return None
    if now is None:
        today = datetime.now(timezone.utc).date()
    elif isinstance(now, datetime):
        today = now.astimezone(timezone.utc).date() if now.tzinfo is not None else now.date()
    else:
        today = now
    return max(0, (today - pub).days)


def snapshot_freshness_notice(
    resolved: ResolvedSnapshot,
    *,
    requested: str = "auto",
    stale_days: int = 3,
    pinned_remind_days: int = 14,
    now: datetime | date | None = None,
) -> dict[str, Any]:
    """Compute structured snapshot lifecycle metadata and any user-facing staleness notice."""
    req = str(requested or "auto").strip()
    pinned = req not in ("", "auto", "latest", "offline") and req != str(resolved.game_data)
    pub = snapshot_published_date(resolved.data)
    published_date = pub.isoformat() if pub is not None else None
    age_days = snapshot_age_days(resolved.data, now=now)

    raw_mp = str(resolved.data.get("meta_pool_day") or "").strip()
    if not raw_mp:
        mp_upd = str(resolved.data.get("meta_pool_updated_at") or "").strip()
        m_mp = _ISO_DATE_RE.match(mp_upd)
        if m_mp:
            raw_mp = f"{m_mp.group(1)}-{m_mp.group(2)}-{m_mp.group(3)}"
    meta_pool_day = raw_mp or None

    stale = False
    notice: str | None = None
    sid = resolved.snapshot_id
    age_suffix = f" ({age_days} days old)" if age_days is not None else ""

    if resolved.source == "bundled":
        stale = True
        notice = (
            f"Using bundled offline fallback snapshot {sid}{age_suffix}; "
            "live TowerBench snapshots could not be reached."
        )
    elif resolved.source == "cache" and not pinned:
        stale = True
        notice = (
            f"Using cached snapshot {sid}{age_suffix} "
            "(live fetch unavailable or --offline)."
        )
    elif pinned:
        if age_days is not None and age_days >= pinned_remind_days:
            pub_s = f" (published {published_date})" if published_date else ""
            notice = (
                f"Pinned snapshot {sid} is {age_days} days old{pub_s}; "
                "pass --snapshot auto when ready to evaluate on the latest meta."
            )
    elif resolved.data.get("status", "active") == "active" and age_days is not None and age_days >= stale_days:
        stale = True
        pub_s = f" (published {published_date})" if published_date else ""
        notice = (
            f"Snapshot {sid} is {age_days} days old{pub_s}; "
            "the daily snapshot pipeline may be lagging or cached."
        )

    return {
        "snapshot_id": sid,
        "source": resolved.source,
        "requested": req,
        "pinned": pinned,
        "published_date": published_date,
        "meta_pool_day": meta_pool_day,
        "age_days": age_days,
        "stale": stale,
        "notice": notice,
    }


def _merge_meta_pool(snap: dict[str, Any], meta_pool: dict[str, Any]) -> dict[str, Any]:
    """Merge compatible meta deck weights from ``meta_pool.json`` into an active snapshot."""
    weights_by_slug = {}
    if isinstance(meta_pool.get("decks"), list):
        for d in meta_pool["decks"]:
            if d.get("slug") and d.get("weight") is not None:
                weights_by_slug[str(d["slug"])] = float(d["weight"])
    elif isinstance(meta_pool.get("weights"), dict):
        weights_by_slug = {str(k): float(v) for k, v in meta_pool["weights"].items()}
    if not weights_by_slug:
        return snap
    sn_decks = snap.get("decks", [])
    if not sn_decks or not all(d.get("slug") in weights_by_slug for d in sn_decks):
        return snap
    merged = json.loads(json.dumps(snap))
    total = sum(max(weights_by_slug[d["slug"]], 0.0) for d in merged["decks"])
    if total <= 0:
        return snap
    for d in merged["decks"]:
        d["weight"] = weights_by_slug[d["slug"]] / total
    if meta_pool.get("updated_at"):
        merged["meta_pool_updated_at"] = meta_pool["updated_at"]
    mp_day = meta_pool.get("meta_pool_day") or meta_pool.get("day")
    if mp_day:
        merged["meta_pool_day"] = str(mp_day)
    return merged


def resolve_snapshot(
    snapshot: str = "auto",
    *,
    tables: str | Path | None = None,
    local_game_data: str | None = None,
    offline: bool = False,
    allow_mismatch: bool = False,
    base_urls: tuple[str, ...] = DEFAULT_SNAPSHOT_BASE_URLS,
    cache_dir: Path | None = None,
    timeout_s: float = 5.0,
) -> ResolvedSnapshot:
    """Resolve a calibration snapshot following the staggered engine/game-data version protocol.

    ``snapshot`` may be:
    - ``"auto"`` (default): matches ``local_game_data`` (detected from ``tables`` if given),
      using active or frozen-cutoff editions seamlessly;
    - ``"offline"``: alias for ``"auto"`` with ``offline=True``;
    - a ``game_data`` version (e.g. ``"16.635.8"``): uses that edition's ``latest.json``;
    - a dated immutable ``snapshot_id`` (e.g. ``"17.456.261213-20261219"``): pins that exact file;
    - a local ``.json`` file path: loads directly from disk.
    """
    if snapshot == "offline":
        offline = True
        snapshot = "auto"

    if local_game_data is None and tables is not None:
        local_game_data = detect_tables_info(tables)["game_data"]

    # Local JSON file shortcut (useful for testing and offline air-gapped workflows)
    p = Path(snapshot)
    if snapshot not in ("auto", "latest") and p.suffix == ".json" and p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        return _finalize_resolution(data, "local_file", local_game_data, active_ver=None,
                                    allow_mismatch=allow_mismatch, tables=tables)

    cdir = cache_dir or default_cache_dir()
    index, idx_src = load_index(base_urls=base_urls, cache_dir=cdir, offline=offline, timeout_s=timeout_s)
    editions: dict[str, Any] = index.get("editions", {})
    active_ver = str(index.get("active_game_data") or "")

    target_rel: str | None = None
    target_ver: str | None = None
    pinned = False

    if snapshot in ("auto", "latest"):
        if local_game_data and local_game_data in editions:
            target_ver = local_game_data
            target_rel = editions[target_ver]["latest_url"]
        elif local_game_data and editions:
            # Bump-proof within the same major version: highest published edition <= local_game_data
            # sharing the same major version. Cross-major jumps require --allow-mismatch.
            local_k = _ver_key(local_game_data)
            local_maj = _major_ver(local_game_data)
            compat = [v for v in editions if _ver_key(v) <= local_k]
            same_major = [v for v in compat if _major_ver(v) == local_maj]
            if same_major:
                target_ver = max(same_major, key=_ver_key)
                target_rel = editions[target_ver]["latest_url"]
            elif allow_mismatch:
                target_ver = max(compat, key=_ver_key) if compat else min(editions, key=_ver_key)
                target_rel = editions[target_ver]["latest_url"]
            else:
                avail = ", ".join(sorted(editions.keys(), key=_ver_key)) or "(none)"
                if compat:
                    raise SnapshotVersionMismatchError(
                        f"Local crforge game_data {local_game_data!r} has a different major version than all "
                        f"published TowerBench editions (available: {avail}). Run `towerbench snapshots` to inspect "
                        f"supported editions, update crforge tables to match an active edition, or pass "
                        f"`--allow-mismatch` to run uncalibrated."
                    )
                raise SnapshotVersionMismatchError(
                    f"Local crforge game_data {local_game_data!r} is older than all published TowerBench editions "
                    f"(available: {avail}). Update your local crforge tables (or pass `--snapshot {local_game_data}` "
                    f"once published / `--allow-mismatch` to run uncalibrated); run `towerbench snapshots` to list editions."
                )
        elif active_ver and active_ver in editions:
            target_ver = active_ver
            target_rel = editions[target_ver]["latest_url"]
        elif editions:
            target_ver = max(editions.keys(), key=_ver_key)
            target_rel = editions[target_ver]["latest_url"]
    elif snapshot in editions:
        target_ver = snapshot
        target_rel = editions[target_ver]["latest_url"]
    else:
        # Search for exact snapshot_id across editions
        for ver, ed in editions.items():
            if snapshot in ed.get("snapshots", []) or snapshot == ed.get("latest_snapshot_id"):
                target_ver = ver
                target_rel = f"{ver}/{snapshot}.json"
                pinned = True
                break
        if target_rel is None:
            # Allow direct "<ver>-<date>" style lookup even if not listed in bundled index
            ver_prefix = snapshot.split("-", 1)[0]
            target_ver = ver_prefix
            target_rel = f"{ver_prefix}/{snapshot}.json"
            pinned = True

    data: dict[str, Any] | None = None
    src = idx_src
    if target_rel is not None and idx_src != "bundled":
        data, src = _fetch_or_cache_json(
            target_rel, base_urls=base_urls, cache_dir=cdir, offline=offline, timeout_s=timeout_s,
        )
    if data is None:
        fb = _load_bundled_fallback()
        if snapshot not in ("auto", "latest") and snapshot not in (fb.get("snapshot_id"), fb.get("game_data")):
            raise FileNotFoundError(
                f"snapshot {snapshot!r} could not be fetched and does not match bundled fallback "
                f"{fb.get('snapshot_id')!r}"
            )
        data = fb
        src = "bundled"

    # Merge active edition's 2-day meta pool unless pinned to an immutable snapshot or frozen
    ed_info = editions.get(str(data.get("game_data", "")), {})
    if not pinned and data.get("status", ed_info.get("status")) == "active":
        meta_rel = ed_info.get("meta_pool_url")
        if meta_rel and src != "bundled":
            meta, _ = _fetch_or_cache_json(
                meta_rel, base_urls=base_urls, cache_dir=cdir, offline=offline, timeout_s=timeout_s,
            )
            if meta is not None:
                data = _merge_meta_pool(data, meta)

    return _finalize_resolution(data, src, local_game_data, active_ver=active_ver or None,
                                allow_mismatch=allow_mismatch, tables=tables)


def _finalize_resolution(
    data: dict[str, Any],
    source: str,
    local_game_data: str | None,
    *,
    active_ver: str | None,
    allow_mismatch: bool,
    tables: str | Path | None = None,
) -> ResolvedSnapshot:
    check_schema_compat(data, label=f"Snapshot {data.get('snapshot_id') or '<unknown>'}")
    from .local_fit import _independent
    _independent(data)
    snap_ver = str(data.get("game_data", ""))
    sid = data.get("snapshot_id")
    mismatch_reasons: list[str] = []
    frozen_notice: str | None = None

    if local_game_data and snap_ver and local_game_data != snap_ver:
        same_major = _major_ver(snap_ver) == _major_ver(local_game_data)
        if _ver_key(snap_ver) < _ver_key(local_game_data) and same_major:
            # Bump-proof within same major version: published snapshot trails newer local crforge
            frozen_notice = (
                f"Note: local crforge is {local_game_data}; using compatible TowerBench snapshot "
                f"{sid} ({snap_ver})."
            )
        elif _ver_key(snap_ver) < _ver_key(local_game_data):
            msg = (
                f"Snapshot {sid} ({snap_ver}) has a different major version than local crforge "
                f"game_data ({local_game_data})."
            )
            if not allow_mismatch:
                raise SnapshotVersionMismatchError(
                    msg + f" Try `--snapshot {local_game_data}` (if published), run `towerbench snapshots`, "
                    f"update crforge, or pass `--allow-mismatch` to run uncalibrated."
                )
            mismatch_reasons.append(msg)
        else:
            # Snapshot is NEWER than local crforge -> may contain cards missing from local tables
            msg = (
                f"Snapshot {sid} ({snap_ver}) is newer than local crforge "
                f"game_data ({local_game_data})."
            )
            if not allow_mismatch:
                raise SnapshotVersionMismatchError(
                    msg + f" Try `--snapshot {local_game_data}` to match your local crforge tables, "
                    f"update crforge, or pass `--allow-mismatch` to run uncalibrated."
                )
            mismatch_reasons.append(msg)

    if tables is not None:
        deck_errs = validate_snapshot_decks(data, tables)
        if deck_errs:
            preview = "; ".join(deck_errs[:4])
            extra = f" (+{len(deck_errs) - 4} more)" if len(deck_errs) > 4 else ""
            msg = (
                f"Snapshot {sid} ({snap_ver}) contains decks unsupported by local crforge tables "
                f"({local_game_data or tables}): {preview}{extra}."
            )
            if not allow_mismatch:
                pin_hint = f" Try `--snapshot {local_game_data}`," if local_game_data else ""
                raise SnapshotVersionMismatchError(
                    msg + f"{pin_hint} run `towerbench snapshots` to pick a compatible edition, or update crforge."
                )
            mismatch_reasons.append(msg)

    mismatch_warn: str | None = None
    if mismatch_reasons:
        mismatch_warn = " ".join(mismatch_reasons) + " Calibrated Elo disabled due to version mismatch."

    if frozen_notice is None and data.get("status") == "frozen":
        tail = f" (active leaderboard is now {active_ver})" if active_ver and active_ver != snap_ver else ""
        frozen_notice = f"Note: using frozen cutoff edition {snap_ver}{tail}."

    return ResolvedSnapshot(
        data=data,
        source=source,
        frozen_notice=frozen_notice,
        version_mismatch_warning=mismatch_warn,
    )


def list_snapshots(*, base_urls: tuple[str, ...] = DEFAULT_SNAPSHOT_BASE_URLS,
                   cache_dir: Path | None = None, offline: bool = False) -> dict[str, Any]:
    """Return all available active and frozen editions from ``snapshots/index.json``."""
    idx, src = load_index(base_urls=base_urls, cache_dir=cache_dir, offline=offline)
    return {"source": src, **idx}


def ensure_artifact(
    url: str,
    *,
    fallback_urls: tuple[str, ...] | list[str] = (),
    sha256: str | None = None,
    ref_id: str,
    filename: str | None = None,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
    offline: bool = False,
    timeout_s: float = 120.0,
) -> Path:
    """Ensure an upstream weight file or source archive exists locally and passes SHA-256 verification."""
    fname = filename or Path(urllib.request.url2pathname(url.split("?", 1)[0])).name or "artifact.bin"

    # 1. Explicit local --weights-dir override
    if weights_dir is not None:
        wdir = Path(weights_dir)
        for cand in (wdir / ref_id / fname, wdir / fname):
            if cand.exists():
                if sha256:
                    got = sha256_file(cand)
                    if got != sha256:
                        raise ValueError(f"SHA-256 mismatch for {cand}: got {got}, expected {sha256}")
                return cand

    # 2. Local cache (~/.cache/towerbench/models/<ref_id>/<fname>)
    cdir = cache_dir or default_cache_dir()
    dest = cdir / "models" / ref_id / fname
    if dest.exists():
        if not sha256 or sha256_file(dest) == sha256:
            return dest
        dest.unlink()

    if offline:
        raise FileNotFoundError(
            f"reference artifact {fname!r} for {ref_id!r} not found in cache ({dest}) while --offline is set"
        )

    # 3. Download directly from primary URL (then any fallback URLs) atomically
    dest.parent.mkdir(parents=True, exist_ok=True)
    candidates = [url, *[u for u in fallback_urls if u and u != url]]
    last_exc: Exception | None = None
    for cand_url in candidates:
        req = urllib.request.Request(cand_url, headers={"User-Agent": "towerbench-eval"})
        fd, tmp_name = tempfile.mkstemp(prefix=f".{fname}.", suffix=".tmp", dir=str(dest.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as out_f, urllib.request.urlopen(req, timeout=timeout_s) as resp:
                shutil.copyfileobj(resp, out_f, length=1 << 20)
            if sha256:
                got = sha256_file(tmp_path)
                if got != sha256:
                    raise ValueError(f"SHA-256 mismatch downloading {cand_url}: got {got}, expected {sha256}")
            tmp_path.replace(dest)
            return dest
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def ensure_source_archive(
    url: str,
    *,
    sha256: str | None = None,
    ref_id: str,
    subdir_name: str = "src",
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
    offline: bool = False,
) -> Path:
    """Download and safely extract a pinned upstream tar.gz archive (e.g. GitHub commit tarball)."""
    cdir = cache_dir or default_cache_dir()
    extract_root = cdir / "models" / ref_id / subdir_name
    marker = extract_root / ".extracted_ok"
    if marker.exists():
        entries = [p for p in extract_root.iterdir() if p.is_dir()]
        return entries[0] if len(entries) == 1 else extract_root

    tar_path = ensure_artifact(
        url, sha256=sha256, ref_id=ref_id, filename=f"{subdir_name}.tar.gz",
        cache_dir=cdir, weights_dir=weights_dir, offline=offline,
    )
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        # Guard against path traversal
        root_res = extract_root.resolve()
        for member in tf.getmembers():
            dest = (extract_root / member.name).resolve()
            if not str(dest).startswith(str(root_res)):
                raise ValueError(f"unsafe path in archive {tar_path}: {member.name}")
        tf.extractall(extract_root)
    marker.write_text(sha256 or "ok", encoding="utf-8")
    entries = [p for p in extract_root.iterdir() if p.is_dir()]
    return entries[0] if len(entries) == 1 else extract_root


# ------------------------------------------------------------------
# Dynamic opponent pool availability, presets, and fallback selection
# ------------------------------------------------------------------
OPPONENT_PRESETS = ("auto", "default", "top", "mid", "entry", "onnx", "all")


def is_reference_cached(
    ref_spec: dict[str, Any],
    *,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
) -> bool:
    """Return True if the reference opponent's weight file is already present locally."""
    url = str(ref_spec.get("weights_url") or "")
    ref_id = str(ref_spec.get("id") or "")
    if not url or not ref_id:
        return False
    fname = Path(urllib.request.url2pathname(url.split("?", 1)[0])).name or "artifact.bin"
    if weights_dir is not None:
        wdir = Path(weights_dir)
        for cand in (wdir / ref_id / fname, wdir / fname):
            if cand.exists():
                return True
    cdir = cache_dir or default_cache_dir()
    return (cdir / "models" / ref_id / fname).exists()


def is_reference_runnable(
    ref_spec: dict[str, Any],
    *,
    allow_withdrawn: bool = False,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
    client_version: str | None = None,
) -> tuple[bool, str | None]:
    """Check whether a snapshot reference opponent can run in this local Python environment."""
    import importlib
    import importlib.util

    status = str(ref_spec.get("status") or "active").lower()
    if status == "withdrawn" and not allow_withdrawn:
        return False, "withdrawn upstream"
    if status == "withdrawn" and allow_withdrawn and not is_reference_cached(
        ref_spec, cache_dir=cache_dir, weights_dir=weights_dir
    ):
        return False, "withdrawn upstream and not in local cache"

    min_cli = ref_spec.get("min_client_version")
    if min_cli:
        cur = client_version or _client_version()
        if _ver_key(cur) < _ver_key(str(min_cli)):
            return False, f"requires towerbench>={min_cli} (installed: {cur}); run `pip install -U towerbench`"

    runtime = str(ref_spec.get("runtime") or "").lower()
    if runtime == "torch":
        if importlib.util.find_spec("torch") is None:
            return False, "PyTorch (`torch`) not installed"
    elif runtime == "onnxruntime":
        if importlib.util.find_spec("onnxruntime") is None:
            return False, "`onnxruntime` not installed"

    adapter = str(ref_spec.get("adapter") or "")
    mod_name, sep, fn_name = adapter.partition(":")
    if not mod_name:
        return False, "missing adapter spec"
    try:
        if importlib.util.find_spec(mod_name) is None:
            return False, f"adapter {mod_name!r} unavailable (upgrade towerbench-eval)"
    except (ModuleNotFoundError, ValueError):
        return False, f"adapter {mod_name!r} unavailable (upgrade towerbench-eval)"

    if sep and fn_name:
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:
            return False, f"adapter {mod_name!r} failed to import ({type(exc).__name__}: {exc})"
        if not hasattr(mod, fn_name):
            return False, f"adapter factory {adapter!r} unavailable (run `pip install -U towerbench`)"

    return True, None


def _pick_balanced_bracket(candidates: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    """Pick up to ``k`` opponents anchored at the strongest bot + mid and calibration tiers.

    Always includes the #1 highest-Elo active runnable opponent so strong new models (even
    stronger than the current leaderboard leader) are tested against the ceiling rather than
    saturating at 100% against weaker anchors. Remaining slots target ~120 and ~220 Elo below
    the #1 anchor (avoiding 400–500 Elo stomp opponents unless no closer anchors exist).
    """
    ordered = sorted(candidates, key=lambda r: float(r.get("snapshot_elo") or 1200.0), reverse=True)
    if len(ordered) <= k:
        return ordered
    top = ordered[0]
    top_elo = float(top.get("snapshot_elo") or 1200.0)
    # If the snapshot explicitly curates >=k defaults AND already includes the #1 strongest bot, honor it
    defaults = [r for r in ordered if r.get("default", False)]
    if len(defaults) >= k and defaults[0]["id"] == top["id"]:
        return defaults[:k]

    chosen: list[dict[str, Any]] = [top]
    chosen_ids = {top["id"]}
    # Target spacing below #1: ~120 Elo (upper-mid) and ~220 Elo (lower-mid calibration floor)
    step = 115.0 if k <= 3 else (240.0 / max(k - 1, 1))
    targets = [top_elo - step * i for i in range(1, k)]
    for target in targets:
        rem = [r for r in ordered if r["id"] not in chosen_ids]
        if not rem:
            break
        best = min(
            rem,
            key=lambda r: (
                abs(float(r.get("snapshot_elo") or 1200.0) - target),
                0 if r.get("default", False) else 1,
                -float(r.get("snapshot_elo") or 1200.0),
            ),
        )
        chosen.append(best)
        chosen_ids.add(best["id"])
    chosen.sort(key=lambda r: float(r.get("snapshot_elo") or 1200.0), reverse=True)
    return chosen


def select_reference_opponents(
    refs: list[dict[str, Any]],
    selector: str = "auto",
    *,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resolve an opponent preset (``auto|default|top|mid|entry|onnx|all``) into runnable reference specs."""
    sel = (selector or "auto").strip().lower()
    warnings: list[str] = []
    runnable: list[dict[str, Any]] = []
    for r in refs:
        # Never auto-select specialist-only references in presets; users must specify them explicitly by ID.
        if r.get("specialist_only"):
            continue
        ok, reason = is_reference_runnable(r, allow_withdrawn=False, cache_dir=cache_dir, weights_dir=weights_dir)
        if ok:
            runnable.append(r)
        elif r.get("default", False) and sel in ("auto", "default"):
            warnings.append(f"Skipped default opponent {r['id']!r}: {reason}.")

    ordered = sorted(runnable, key=lambda r: float(r.get("snapshot_elo") or 1200.0), reverse=True)
    if sel in ("auto", "default"):
        return _pick_balanced_bracket(ordered, k=3), warnings
    if sel == "top":
        return ordered[:3], warnings
    if sel == "mid":
        if len(ordered) <= 3:
            return ordered, warnings
        mid = len(ordered) // 2
        start = max(0, min(len(ordered) - 3, mid - 1))
        return ordered[start : start + 3], warnings
    if sel == "entry":
        return ordered[-3:], warnings
    if sel == "onnx":
        return [r for r in ordered if str(r.get("runtime") or "").lower() == "onnxruntime"], warnings
    if sel == "all":
        return ordered, warnings
    raise ValueError(f"unknown opponent preset {selector!r}; expected one of {OPPONENT_PRESETS}")


def nearest_fallback_candidates(
    refs: list[dict[str, Any]],
    failed_spec: dict[str, Any],
    *,
    excluded_ids: set[str],
    onnx_only: bool = False,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return active runnable substitutes ordered by proximity to ``failed_spec['snapshot_elo']``."""
    target_elo = float(failed_spec.get("snapshot_elo") or 1200.0)
    pool: list[dict[str, Any]] = []
    for r in refs:
        if r["id"] in excluded_ids:
            continue
        if r.get("specialist_only"):
            continue
        if onnx_only and str(r.get("runtime") or "").lower() != "onnxruntime":
            continue
        ok, _ = is_reference_runnable(r, allow_withdrawn=False, cache_dir=cache_dir, weights_dir=weights_dir)
        if ok:
            pool.append(r)
    pool.sort(key=lambda r: (abs(float(r.get("snapshot_elo") or 1200.0) - target_elo), -float(r.get("snapshot_elo") or 0.0)))
    return pool
