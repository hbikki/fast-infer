# SPDX-License-Identifier: Apache-2.0
"""fast-infer MoE — Per-model tile configs.

Per-shape tuned data (tile configs, SITL threshold, overlap threshold)
lives in JSON sidecars under ``tuned_configs/<hw>/<shape>.json``. This
module:

  * Loads + caches those sidecars on first lookup.
  * Validates entries strictly (unknown keys raise — typos can't pass
    silently).
  * Falls back to ``_make_fallback`` heuristics for shapes with no
    sidecar.

Logic (validation, fallback heuristic, lookup) stays in Python; data
(per-shape tuned numbers) lives in JSON. Adding a new model is a pure
JSON workflow with no Python edit.

Filename is the source of truth for shape and hardware:
  * ``tuned_configs/<hw>/E={E},N={N},K={K},topk={topk}.json``
The directory carries hw; the filename carries the shape tuple. The
JSON body never needs to repeat them. Files that don't match this
pattern are skipped with a warning — the loader never raises and never
adds CUDA ops, so a malformed sidecar can't fail or split a CUDA graph.
"""

import bisect
import functools
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("fast_infer.moe.configs")

# tuned_configs/<hw>/E=<int>,N=<int>,K=<int>,topk=<int>[,qs=<str>].json
# The optional qs=... suffix carries the quant-scheme discriminator
# (currently only "blockBxB" matters — see _qs_for_block_shape). Two
# tuned configs at the same shape but different quant schemes need
# different files because the kernel's tile-shape neighborhood
# differs (block mode forces BLOCK_N==BLOCK_K==B; per-iter scale loads
# shift the optimal num_stages/num_warps).
_FILENAME_RE = re.compile(
    r"^E=(?P<E>\d+),N=(?P<N>\d+),K=(?P<K>\d+),topk=(?P<topk>\d+)"
    r"(?:,qs=(?P<qs>[A-Za-z0-9]+))?\.json$"
)


def _qs_for_block_shape(block_shape) -> Optional[str]:
    """Map a runtime block_shape to the filename's qs= discriminator.

    ``None`` → no suffix (default file). ``(B, B)`` → ``"block{B}x{B}"``.
    Non-square block_shape is rejected upstream by the kernel; here we
    just normalize to the canonical string used in filenames.
    """
    if block_shape is None:
        return None
    bn, bk = int(block_shape[0]), int(block_shape[1])
    return f"block{bn}x{bk}"


def _shape_key(E: int, N: int, K: int, topk: int, qs: Optional[str]) -> str:
    """Lookup key matching the filename layout, with qs as discriminator.

    Examples:
        _shape_key(512, 64, 2048, 10, None)            -> "E=512,N=64,K=2048,topk=10"
        _shape_key(512, 64, 2048, 10, "block128x128")  -> "E=512,N=64,K=2048,topk=10,qs=block128x128"
    """
    base = f"E={E},N={N},K={K},topk={topk}"
    return f"{base},qs={qs}" if qs else base

# All config fields with their defaults. Acts as the schema whitelist —
# keys outside this set are rejected by ``_complete(strict=True)``.
_ALL_FIELDS = {
    "BLOCK_M": 16,
    "BLOCK_N": 128,
    "BLOCK_K": 128,
    "GROUP_M": 1,
    "num_warps": 4,
    "num_stages": 4,
    "use_block_ptr": False,
    "use_dynamic_tma": False,
    "use_ws": False,
    "split_k2": 1,
}


def _complete(cfg: Dict[str, Any], *, strict: bool = False) -> Dict[str, Any]:
    """Fill defaults for missing fields. Returns a new dict.

    ``strict=True`` (used on the JSON-load path) raises ``ValueError``
    if ``cfg`` contains keys outside the schema. The in-code call sites
    use ``strict=False`` for backward compatibility — they only build
    cfgs from this module's own constants, so unknown keys aren't a
    realistic risk there.
    """
    unknown = set(cfg.keys()) - set(_ALL_FIELDS.keys())
    if unknown:
        if strict:
            raise ValueError(
                f"Unknown config keys: {sorted(unknown)}. "
                f"Valid keys: {sorted(_ALL_FIELDS.keys())}"
            )
        # Drop unknowns silently in non-strict mode (old behavior).
        cfg = {k: v for k, v in cfg.items() if k in _ALL_FIELDS}
    out = dict(_ALL_FIELDS)
    out.update(cfg)
    return out


def _validate(cfg: Dict[str, Any], N: int, K: int) -> Dict[str, Any]:
    """Validate config against model dimensions, fix if needed.

    Note: BLOCK_M does NOT need to divide M — the router pads token
    counts to BLOCK_M multiples. The kernel sees padded num_tokens_pp.
    """
    bn = cfg["BLOCK_N"]
    bk = cfg["BLOCK_K"]
    # BN must divide N
    if N % bn != 0:
        for bn_try in [128, 64, 32]:
            if N % bn_try == 0:
                cfg["BLOCK_N"] = bn_try
                break
    # BK must divide K
    if K % bk != 0:
        for bk_try in [128, 256, 64]:
            if K % bk_try == 0:
                cfg["BLOCK_K"] = bk_try
                break
    # GROUP_M must be >= 1 (0 causes div-by-zero in kernel swizzle)
    if cfg["GROUP_M"] < 1:
        cfg["GROUP_M"] = 1
    # split_k2 must divide NUM_K_OUT
    num_k_out = K // cfg["BLOCK_K"]
    sk2 = cfg["split_k2"]
    if sk2 > 1 and num_k_out % sk2 != 0:
        cfg["split_k2"] = 1
    return cfg


# ============================================================
# Per-model configs — sourced from JSON sidecars
# ============================================================
# All per-shape tuned data lives in tuned_configs/<hw>/<shape>.json.
# CONFIGS / SITL_MAX_PAIRS / OVERLAP_MIN_M remain as the empty Python
# tables for any host-specific overrides a downstream user might want
# to drop in without authoring a JSON file. The JSON sidecars take
# precedence over these on lookup.

CONFIGS: Dict[str, Dict[int, Dict[str, Any]]] = {}
SITL_MAX_PAIRS: Dict[str, int] = {}
OVERLAP_MIN_M: Dict[str, int] = {}


# ============================================================
# Fallback config generator for unknown models
# ============================================================


def _make_fallback(num_tokens: int, E: int, N: int, K: int) -> Dict[str, Any]:
    """Generate a reasonable config for any model shape."""
    # Pick BN that divides N
    for bn in [128, 64, 32]:
        if N % bn == 0:
            break
    # Pick BK that divides K
    for bk in [256, 128, 64]:
        if K % bk == 0:
            break
    if num_tokens <= 8:
        cfg = {
            "BLOCK_M": 8,
            "BLOCK_N": bn,
            "BLOCK_K": bk,
            "GROUP_M": 1,
            "num_warps": 4,
            "num_stages": 4,
            "use_dynamic_tma": True,
        }
    elif num_tokens <= 64:
        cfg = {
            "BLOCK_M": 16,
            "BLOCK_N": bn,
            "BLOCK_K": bk,
            "GROUP_M": 4,
            "num_warps": 8,
            "num_stages": 3,
            "use_block_ptr": True,
        }
    elif num_tokens <= 512:
        cfg = {
            "BLOCK_M": 64,
            "BLOCK_N": bn,
            "BLOCK_K": min(bk, 128),
            "GROUP_M": 1,
            "num_warps": 8,
            "num_stages": 5,
            "use_block_ptr": True,
        }
    else:
        cfg = {
            "BLOCK_M": 128,
            "BLOCK_N": bn,
            "BLOCK_K": min(bk, 128),
            "GROUP_M": 1,
            "num_warps": 8,
            "num_stages": 4,
        }
    return _complete(cfg)


# ============================================================
# Tuned-config JSON sidecar loading
# ============================================================
# Per-shape best-tile-config tables are stored as JSON sidecars under
# the directory registered via ``register_tuned_dir(...)`` (typically
# ``src/fast_infer/ops/fast_fp8_moe/tuned_configs/<hw>/<shape>.json``).
# We load them lazily on first ``get_config()`` call so callers see the
# tuned values instead of the literal CONFIGS dict above.
#
# JSON schema::
#
#   {
#     "shape": {"E": 512, "N": 64, "K": 2048, "topk": 10},
#     "hw": "h200",
#     "sitl_max_pairs": 20,         # optional
#     "overlap_min_m": 16384,       # optional
#     "buckets": {                  # required
#       "1":  {"BLOCK_M": ..., ...},
#       "16": {...},
#       ...
#     }
#   }
#
# All bucket cfg dicts go through ``_complete(strict=True)``, so a typo
# in any bucket's key (e.g. ``"BLCK_M"``) raises ``ValueError`` at load
# time rather than being silently dropped.

_TUNED_DIRS: list[Path] = []


def register_tuned_dir(path: Path) -> None:
    """Tell the kernel where a directory of tuned-config sidecars lives.

    The kernel package ships no sidecars itself: the op layer that
    serves this kernel (e.g. ``fast_infer.ops.fast_fp8_moe``) calls
    this at import time to point us at its own ``tuned_configs/``
    directory. Multiple registrations are allowed; later registrations
    override earlier ones on shape-key conflict.

    Clears the load + lookup caches so the next call re-scans.
    """
    p = Path(path)
    if p not in _TUNED_DIRS:
        _TUNED_DIRS.append(p)
    # Force a re-scan on next access.
    _load_tuned_for_hw.cache_clear()
    _get_config_cached.cache_clear()
    get_sitl_max_pairs.cache_clear()
    get_overlap_min_m.cache_clear()
    _LOGGED_SHAPES.clear()

_HW_DETECT_CACHE: Optional[str] = None


def _hw_key() -> str:
    """Detect the hardware key.

    Honors ``FAST_INFER_HW`` override. Cached.
    """
    global _HW_DETECT_CACHE
    if _HW_DETECT_CACHE is not None:
        return _HW_DETECT_CACHE
    override = os.environ.get("FAST_INFER_HW")
    if override:
        _HW_DETECT_CACHE = override
        return override
    try:
        import torch  # local import: this module is imported on CPU hosts too
        if not torch.cuda.is_available():
            _HW_DETECT_CACHE = "cpu"
            return "cpu"
        name = torch.cuda.get_device_properties(0).name.lower()
    except Exception:  # noqa: BLE001
        _HW_DETECT_CACHE = "unknown"
        return "unknown"
    if "h200" in name:
        _HW_DETECT_CACHE = "h200"
    elif "h100" in name:
        _HW_DETECT_CACHE = "h100"
    elif "b200" in name:
        _HW_DETECT_CACHE = "b200"
    else:
        _HW_DETECT_CACHE = "unknown"
    return _HW_DETECT_CACHE


class _TunedShape:
    """Per-shape data loaded from a single JSON sidecar."""
    __slots__ = ("buckets", "sitl_max_pairs", "overlap_min_m", "source")

    def __init__(
        self,
        buckets: Dict[int, Dict[str, Any]],
        sitl_max_pairs: Optional[int],
        overlap_min_m: Optional[int],
        source: Path,
    ):
        self.buckets = buckets
        self.sitl_max_pairs = sitl_max_pairs
        self.overlap_min_m = overlap_min_m
        self.source = source


@functools.lru_cache(maxsize=1)
def _load_tuned_for_hw() -> Dict[str, _TunedShape]:
    """Scan ``tuned_configs/<hw>/`` for sidecar JSONs.

    Filename is the source of truth for shape — files matching
    ``E={E},N={N},K={K},topk={topk}.json`` contribute one entry keyed
    by ``"E={E},N={N},K={K},topk={topk}"`` (the same key
    ``_get_config_cached`` uses for lookup). The JSON body's
    ``shape``/``hw``/``model``/``notes`` fields (if present) are
    ignored — kept by the tuner only for human readability.

    Robustness contract:
      * Filenames that don't match the pattern → warning + skip.
      * JSON parse errors → warning + skip the whole file.
      * Missing/non-dict ``buckets`` → warning + skip.
      * A single bad bucket (typo'd key, non-int label, non-dict value)
        → warning + skip THAT bucket; remaining buckets still load.
      * Bad ``sitl_max_pairs`` / ``overlap_min_m`` types → warning,
        treat as absent.

    The loader never raises and never issues CUDA work, so a malformed
    sidecar cannot fail or split a CUDA graph — inference falls
    through to the Python ``CONFIGS`` override hook or the
    ``_make_fallback`` heuristic.
    """
    out: Dict[str, _TunedShape] = {}
    hw = _hw_key()
    if not _TUNED_DIRS:
        return out

    for tuned_root in _TUNED_DIRS:
        cfg_dir = tuned_root / hw
        if not cfg_dir.is_dir():
            continue

        for path in sorted(cfg_dir.glob("*.json")):
            if path.name.startswith("."):
                continue

            m = _FILENAME_RE.match(path.name)
            if m is None:
                logger.warning(
                    "skipping %s — filename does not match expected pattern "
                    "E=<int>,N=<int>,K=<int>,topk=<int>[,qs=<str>].json",
                    path,
                )
                continue
            E = int(m.group("E"))
            N = int(m.group("N"))
            K = int(m.group("K"))
            topk = int(m.group("topk"))
            qs = m.group("qs")  # str or None
            key = _shape_key(E, N, K, topk, qs)

            try:
                with path.open() as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                logger.warning(
                    "skipping %s — read/parse error: %s",
                    path, exc,
                )
                continue

            if not isinstance(data, dict):
                logger.warning(
                    "skipping %s — top-level JSON must be an object",
                    path,
                )
                continue

            buckets = data.get("buckets")
            if not isinstance(buckets, dict) or not buckets:
                logger.warning(
                    "skipping %s — 'buckets' missing or empty",
                    path,
                )
                continue

            bucket_map: Dict[int, Dict[str, Any]] = {}
            for m_str, cfg in buckets.items():
                try:
                    m_int = int(m_str)
                except (TypeError, ValueError):
                    logger.warning(
                        "%s: skipping bucket %r — label must be integer",
                        path, m_str,
                    )
                    continue
                if not isinstance(cfg, dict):
                    logger.warning(
                        "%s: skipping bucket %s — value must be a dict",
                        path, m_str,
                    )
                    continue
                try:
                    bucket_map[m_int] = _complete(cfg, strict=True)
                except ValueError as exc:
                    logger.warning(
                        "%s: skipping bucket %s — %s",
                        path, m_str, exc,
                    )
                    continue

            if not bucket_map:
                logger.warning(
                    "skipping %s — no valid buckets after schema check",
                    path,
                )
                continue

            smp = data.get("sitl_max_pairs")
            if smp is not None and not isinstance(smp, int):
                logger.warning(
                    "%s: 'sitl_max_pairs' must be int, "
                    "got %s — ignoring",
                    path, type(smp).__name__,
                )
                smp = None
            omm = data.get("overlap_min_m")
            if omm is not None and not isinstance(omm, int):
                logger.warning(
                    "%s: 'overlap_min_m' must be int, "
                    "got %s — ignoring",
                    path, type(omm).__name__,
                )
                omm = None

            out[key] = _TunedShape(
                buckets=bucket_map,
                sitl_max_pairs=smp,
                overlap_min_m=omm,
                source=path,
            )
            logger.info(
                "loaded %s (%d buckets%s%s)",
                path,
                len(bucket_map),
                f", sitl_max_pairs={smp}" if smp is not None else "",
                f", overlap_min_m={omm}" if omm is not None else "",
            )
    return out


def reload_tuned_configs() -> None:
    """Force re-scan of the tuned_configs/<hw>/ dir.
    Useful right after the tuner writes new files."""
    _load_tuned_for_hw.cache_clear()
    _get_config_cached.cache_clear()
    get_sitl_max_pairs.cache_clear()
    get_overlap_min_m.cache_clear()
    _LOGGED_SHAPES.clear()


# ============================================================
# Cached lookup
# ============================================================


@functools.lru_cache(maxsize=1024)
def _get_config_cached(
    num_tokens: int,
    E: int,
    N: int,
    K: int,
    top_k: int,
    qs: Optional[str],
) -> tuple:
    """Internal cached lookup — returns frozen tuple for safe caching.

    ``qs`` is the quant-scheme discriminator (currently
    ``"blockBxB"`` or ``None``). Lookup tries the qs-specific JSON
    first; if it's missing, falls through to the no-qs JSON with a
    one-time INFO ``downgraded`` log. This matches the runtime's
    today behavior (tile-shape gets stomped by block-mode anyway) but
    surfaces the gap so it gets fixed by re-tuning.

    Logs (INFO) which source supplied the config the *first* time a
    given ``(E, N, K, top_k, qs)`` shape is resolved. The lru_cache
    means this body runs once per (num_tokens, …) tuple, so the
    "have we logged this shape before" check is a tiny per-shape set
    membership test, with zero cost on the hot path.
    """
    primary_key = _shape_key(E, N, K, top_k, qs)
    fallback_key = _shape_key(E, N, K, top_k, None) if qs else None

    tuned_index = _load_tuned_for_hw()

    # 1. qs-specific tuned JSON (if requested).
    if qs is not None and primary_key in tuned_index:
        cfg = _pick_bucket(tuned_index[primary_key].buckets, num_tokens)
        cfg = _validate(cfg, N, K)
        _log_selection_once(
            primary_key,
            f"tuned_json:{tuned_index[primary_key].source.name}",
        )
        return tuple(sorted(cfg.items()))

    # 2. qs-specific missing → fall through to no-qs JSON if it exists,
    #    with a downgrade log so the gap is visible.
    if qs is not None and fallback_key in tuned_index:
        cfg = _pick_bucket(tuned_index[fallback_key].buckets, num_tokens)
        cfg = _validate(cfg, N, K)
        _log_selection_once(
            primary_key,
            f"tuned_json:{tuned_index[fallback_key].source.name} "
            f"(downgraded — no qs={qs} sidecar; re-tune to close the gap)",
        )
        return tuple(sorted(cfg.items()))

    # 3. No qs requested — try the no-qs JSON directly.
    if qs is None and primary_key in tuned_index:
        cfg = _pick_bucket(tuned_index[primary_key].buckets, num_tokens)
        cfg = _validate(cfg, N, K)
        _log_selection_once(
            primary_key,
            f"tuned_json:{tuned_index[primary_key].source.name}",
        )
        return tuple(sorted(cfg.items()))

    # 4. Python override hook (CONFIGS dict). Walk progressively-less-specific
    # shape-key fallbacks to mirror the legacy lookup behavior.
    for legacy_key in (
        f"E={E},N={N},K={K},topk={top_k}",
        f"E={E},N={N},K={K}",
        f"E={E},N={N},topk={top_k}",
        f"E={E},N={N}",
    ):
        cfgs = CONFIGS.get(legacy_key)
        if cfgs is not None:
            cfg = _pick_bucket(cfgs, num_tokens)
            cfg = _validate(cfg, N, K)
            _log_selection_once(
                primary_key,
                f"python_override:CONFIGS[{legacy_key!r}]",
            )
            return tuple(sorted(cfg.items()))

    # 5. Fallback heuristic.
    cfg = _validate(_make_fallback(num_tokens, E, N, K), N, K)
    _log_selection_once(primary_key, "fallback_heuristic")
    return tuple(sorted(cfg.items()))


def _pick_bucket(cfgs: Dict[int, Dict[str, Any]], num_tokens: int) -> Dict[str, Any]:
    """Bisect-pick the nearest M-bucket cfg, returning a *copy* of the dict."""
    sorted_keys = sorted(cfgs.keys())
    idx = bisect.bisect_left(sorted_keys, num_tokens)
    if idx == 0:
        best = sorted_keys[0]
    elif idx >= len(sorted_keys):
        best = sorted_keys[-1]
    else:
        lo, hi = sorted_keys[idx - 1], sorted_keys[idx]
        best = lo if (num_tokens - lo) <= (hi - num_tokens) else hi
    return cfgs[best].copy()


# Per-shape "have we logged the source yet" set. Module-level so it
# survives across _get_config_cached LRU evictions; cleared by
# reload_tuned_configs(). Not on any hot path — only consulted on
# first lookup per (num_tokens, shape).
_LOGGED_SHAPES: set = set()


def _log_selection_once(shape_key: str, source: str) -> None:
    if shape_key in _LOGGED_SHAPES:
        return
    _LOGGED_SHAPES.add(shape_key)
    logger.info(
        "shape %s -> %s",
        shape_key, source,
    )


def get_config(
    num_tokens: int,
    E: int,
    N: int,
    K: int,
    top_k: int = 8,
    *,
    block_shape: Optional[tuple] = None,
) -> Dict[str, Any]:
    """Get tile config for model shape. LRU cached, returns fresh dict.

    ``block_shape`` is the runtime W-block tuple ``(bn, bk)`` for
    block-FP8 mode, or ``None`` for non-block mode. It picks the
    qs-discriminated tuned JSON (e.g. ``qs=block128x128``); if that
    file isn't present, the lookup falls through to the no-qs file
    with a one-time downgrade log.

    Resolution order:
      1. Tuned JSON sidecar at
         ``tuned_configs/<hw>/E=...,topk=...[,qs=blockBxB].json``.
      2. Tuned no-qs JSON (downgrade fallback when block-tuned missing).
      3. Literal ``CONFIGS`` dict (legacy override hook, empty by default).
      4. ``_make_fallback`` heuristic for unknown shapes.
    """
    qs = _qs_for_block_shape(block_shape)
    return dict(_get_config_cached(num_tokens, E, N, K, top_k, qs))


# ============================================================
# SITL router threshold — per-model, tunable
# ============================================================
# Maximum M*top_k pairs for SITL routing. Above this, moe_align_block_size
# is faster. Comes from the per-shape JSON sidecar (``sitl_max_pairs``);
# falls back to the Python ``SITL_MAX_PAIRS`` override dict, then to
# ``_SITL_DEFAULT`` for unknown shapes.

_SITL_DEFAULT = 24


def _find_tuned_value(E: int, N: int, K: int, top_k: int, attr: str):
    """Walk every loaded sidecar matching the ``(E, N, K, top_k)`` prefix
    (no-qs variant first, then any ``qs=`` variant) and return the
    first non-``None`` value of ``attr`` (e.g. ``"sitl_max_pairs"``).

    Threshold values don't depend on the quant scheme — the route +
    stream-overlap mechanics are scheme-independent — so accepting any
    matching qs variant is correct and lets a block-FP8 sidecar's tuned
    thresholds flow through call sites that don't carry qs (the
    threshold getters don't take ``block_shape``).

    Returns ``None`` if no matching sidecar provides the value.
    """
    tuned_index = _load_tuned_for_hw()
    base = _shape_key(E, N, K, top_k, None)
    candidates = []
    if base in tuned_index:
        candidates.append(tuned_index[base])
    prefix = base + ",qs="
    for k, v in tuned_index.items():
        if k.startswith(prefix):
            candidates.append(v)
    for c in candidates:
        v = getattr(c, attr, None)
        if v is not None:
            return v
    return None


@functools.lru_cache(maxsize=16)
def get_sitl_max_pairs(E: int, N: int, K: int, top_k: int) -> int:
    """Get the SITL max pairs threshold for a model shape."""
    key = f"E={E},N={N},K={K},topk={top_k}"
    v = _find_tuned_value(E, N, K, top_k, "sitl_max_pairs")
    if v is not None:
        return v
    return SITL_MAX_PAIRS.get(key, _SITL_DEFAULT)


# ============================================================
# Route/quant stream overlap threshold — per-model, tunable
# ============================================================
# Minimum M for using parallel streams for route + quant in the prefill path.
# Below this, sequential execution is faster because GPU-side stream sync
# costs ~45µs on H200, which exceeds the overlap savings for small M.
# Comes from the per-shape JSON sidecar (``overlap_min_m``); falls back
# to the Python ``OVERLAP_MIN_M`` override dict, then to ``_OVERLAP_DEFAULT``
# for unknown shapes.

_OVERLAP_DEFAULT = 8192


@functools.lru_cache(maxsize=16)
def get_overlap_min_m(E: int, N: int, K: int, top_k: int) -> int:
    """Get the minimum M for route/quant stream overlap."""
    key = f"E={E},N={N},K={K},topk={top_k}"
    v = _find_tuned_value(E, N, K, top_k, "overlap_min_m")
    if v is not None:
        return v
    return OVERLAP_MIN_M.get(key, _OVERLAP_DEFAULT)
