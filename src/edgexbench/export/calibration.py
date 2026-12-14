"""
FILENAME:       src/edgexbench/export/calibration.py
DESCRIPTION:    Loader and builder for the frozen INT8 calibration set, plus the per-backend
                normalisation and layout conversions.
                Every backend quantises with its own algorithm, and that difference is a result
                worth reporting. What must not differ is the calibration DATA: otherwise a
                cross-platform accuracy comparison measures the sample rather than the hardware.
                The set is therefore chosen once, frozen on disk with a checksum, and loaded
                here by every target.
                Two sources are supported. Raw image directories are preferred, because the
                eval transform can be reproduced exactly. A pre-decoded training cache is the
                fallback for machines without the dataset, and carries a geometry compromise
                documented under GEOMETRY below.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-14
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from edgexbench.core.paths import Paths

# ImageNet-1k channel statistics, matching the training recipe. Held in [0,1] space and scaled
# at use, because the calibration set stores raw uint8 pixels.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Directory and split names never sampled from without an explicit override. Calibrating on the
# split that accuracy is reported on leaks it into the quantised model.
EXCLUDED_DIRS = {"val", "val.x", "valid", "validation", "test", "testing"}
EVAL_SPLITS = {"val", "valid", "validation", "test", "testing"}

# A few hundred images is the usual recommendation across the vendor toolchains. Below about a
# hundred the activation ranges are noisy; above a thousand the computed scales barely move
# while calibration time grows linearly.
DEFAULT_N = 256

# Standard ImageNet evaluation geometry: resize the short side to res / crop_pct, then take the
# central res x res. The ratio is what defines the field of view the model sees at inference.
DEFAULT_CROP_PCT = 0.875

# Upsample factor beyond which a cache-sourced calibration set is called out as a material
# compromise rather than a minor one.
UPSAMPLE_WARN_THRESHOLD = 1.35


class CalibrationError(RuntimeError):
    """Raised when the calibration set is missing, malformed, or the wrong resolution."""


# -----------------------------------------------------------------------------------------
# Paths and loading
# -----------------------------------------------------------------------------------------
def calibration_paths(paths: Paths, task: str, resolution: int) -> tuple[Path, Path]:
    """Resolve the calibration array and its provenance sidecar.

    Args:
        paths: Resolved project layout.
        task: Task identifier.
        resolution: Input side length.

    Returns:
        The array path and the sidecar path.
    """
    base = paths.calibration_dir(task)
    return base / f"calib_{resolution}.npy", base / f"calib_{resolution}.json"


def load_calibration(paths: Paths, task: str, resolution: int, *,
                     limit: int | None = None,
                     override: Path | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Load the frozen calibration images for one task and resolution.

    Args:
        paths: Resolved project layout.
        task: Task identifier.
        resolution: Input side length, which must match the ONNX graph.
        limit: Use at most this many images. None uses the whole set.
        override: Explicit path to an alternative calibration array, for a sensitivity study.

    Returns:
        uint8 NHWC images and the provenance of the set actually loaded.

    Raises:
        CalibrationError: If the set is absent, malformed, or at the wrong resolution.
    """
    npy_path, json_path = calibration_paths(paths, task, resolution)
    if override is not None:
        npy_path = Path(override)
        json_path = npy_path.with_suffix(".json")

    if not npy_path.exists():
        raise CalibrationError(
            f"no calibration set at {npy_path}\n"
            f"  build it first, from raw images:\n"
            f"    python -m edgexbench.export.calibration --task {task} "
            f"--res {resolution} --images-dir datasets/<dataset>\n"
            f"  or from a pre-decoded training cache:\n"
            f"    python -m edgexbench.export.calibration --task {task} "
            f"--res {resolution} --cache-dir datasets/<dataset>_cache")

    data = np.load(npy_path)
    if data.ndim != 4 or data.shape[3] != 3 or data.dtype != np.uint8:
        raise CalibrationError(f"expected uint8 NHWC, found {data.dtype} {data.shape}")
    if data.shape[1] != resolution or data.shape[2] != resolution:
        raise CalibrationError(
            f"calibration images are {data.shape[1]}px but the graph expects {resolution}px. "
            f"Quantisation scales derived at the wrong resolution describe a distribution the "
            f"model never sees.")

    meta: dict[str, Any] = {}
    if json_path.exists():
        try:
            meta = json.loads(json_path.read_text())
        except Exception:
            meta = {}

    if limit and limit < len(data):
        # Safe as a prefix only because the set was already built by a stratified or random
        # draw; it is not a fresh sample of a class-ordered dataset.
        data = data[:limit]

    meta = {**meta, "path": str(npy_path), "n_used": int(len(data)), "res": int(resolution),
            "sha256_16_used": hashlib.sha256(data.tobytes()).hexdigest()[:16]}
    return np.ascontiguousarray(data), meta


# -----------------------------------------------------------------------------------------
# Layout conversions
# -----------------------------------------------------------------------------------------
def to_nchw_float(images: np.ndarray) -> np.ndarray:
    """Convert uint8 NHWC images to normalised float32 NCHW.

    The layout TensorRT and ONNX Runtime expect.

    Args:
        images: uint8 NHWC batch in [0,255].

    Returns:
        Contiguous float32 NCHW, ImageNet-normalised.
    """
    x = images.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def to_nhwc_float(images: np.ndarray) -> np.ndarray:
    """Convert uint8 NHWC images to normalised float32 NHWC.

    The layout TFLite and the Hailo compiler expect.

    Args:
        images: uint8 NHWC batch in [0,255].

    Returns:
        Contiguous float32 NHWC, ImageNet-normalised.
    """
    x = images.astype(np.float32) / 255.0
    return np.ascontiguousarray((x - IMAGENET_MEAN) / IMAGENET_STD)


# -----------------------------------------------------------------------------------------
# Stratified selection
# -----------------------------------------------------------------------------------------
def stratified_indices(groups: Sequence, n_want: int, seed: int) -> np.ndarray:
    """Select indices spread as evenly as possible across groups.

    Used because the subset is small relative to the number of classes. A uniform random draw
    of a few hundred images would leave some classes absent, biasing the activation ranges the
    quantiser derives from them.

    Groups holding fewer items than their quota contribute everything they have, and the
    shortfall is redistributed, so the returned count equals n_want whenever the pool allows.

    The remainder, where the quota does not divide evenly, goes to randomly chosen groups
    rather than the first few. Assigning by position would systematically over-represent
    whichever classes sort earliest.

    Args:
        groups: Group key per item, length equal to the pool size.
        n_want: Number of items wanted.
        seed: Fixed seed, so the selection is reproducible.

    Returns:
        Sorted int64 indices into the pool.

    Raises:
        CalibrationError: If the pool is empty.
    """
    keys = np.asarray(groups)
    total = len(keys)
    if total == 0:
        raise CalibrationError("empty pool")
    if n_want >= total:
        return np.arange(total, dtype=np.int64)

    rng = np.random.default_rng(seed)
    unique = np.unique(keys)
    members = {g: np.flatnonzero(keys == g) for g in unique}

    taken = {g: 0 for g in unique}
    active = [g for g in unique if len(members[g]) > 0]
    remaining = n_want

    # Repeated passes rather than one division: groups smaller than the quota exhaust early,
    # and their unused allocation must be redistributed over those that still have items.
    while remaining > 0 and active:
        base, extra = divmod(remaining, len(active))
        bonus = (set(rng.choice(len(active), size=extra, replace=False).tolist())
                 if extra else set())
        progressed = False
        for i, g in enumerate(list(active)):
            want = base + (1 if i in bonus else 0)
            can = min(want, len(members[g]) - taken[g])
            if can > 0:
                taken[g] += can
                remaining -= can
                progressed = True
            if taken[g] >= len(members[g]):
                active.remove(g)
        if not progressed:
            break

    picked: list[np.ndarray] = []
    for g in unique:
        k = taken[g]
        if k:
            # Which items within a group is also random: taking the first k would bias towards
            # whatever ordering the cache or filesystem happened to produce.
            sel = rng.choice(len(members[g]), size=k, replace=False)
            picked.append(members[g][sel])

    idx = np.concatenate(picked) if picked else np.empty(0, np.int64)
    # Sorted so that reading from a memory-mapped cache is sequential rather than scattered.
    return np.sort(idx).astype(np.int64)


# -----------------------------------------------------------------------------------------
# Source A: raw image directory (preferred)
# -----------------------------------------------------------------------------------------
def build_from_images(images_dir: Path, resolution: int, n: int, seed: int,
                      crop_pct: float = DEFAULT_CROP_PCT) -> tuple[np.ndarray, dict[str, Any]]:
    """Select and decode a calibration set from a dataset tree of raw images.

    The preferred source: the evaluation transform is reproduced exactly, so the calibration
    images are distributed identically to what the model receives at inference.

    Args:
        images_dir: Dataset root. May hold images directly or per-class sub-directories.
        resolution: Output side length.
        n: Number of images to select.
        seed: Fixed seed, so the selection is reproducible.
        crop_pct: Centre-crop ratio; images are resized to resolution / crop_pct first.

    Returns:
        uint8 NHWC images and provenance metadata.

    Raises:
        CalibrationError: If the directory holds no usable images.
    """
    from PIL import Image
    import torchvision.transforms as T

    root = Path(images_dir).expanduser().resolve()
    if not root.is_dir():
        raise CalibrationError(f"not a directory: {root}")

    groups: dict[str, list[Path]] = defaultdict(list)
    for p in root.rglob("*"):
        if p.suffix.lower() not in IMAGE_EXTENSIONS or not p.is_file():
            continue
        rel = p.parent.relative_to(root)
        if {part.lower() for part in rel.parts} & EXCLUDED_DIRS:
            continue
        groups[rel.as_posix()].append(p)
    if not groups:
        raise CalibrationError(f"no images found under {root}")

    groups = {k: sorted(v) for k, v in sorted(groups.items())}
    files = [f for k in groups for f in groups[k]]
    keys = [k for k in groups for _ in groups[k]]

    chosen_idx = stratified_indices(keys, n, seed)
    chosen = [files[i] for i in chosen_idx]

    resize_to = int(round(resolution / crop_pct))
    transform = T.Compose([T.Resize(resize_to), T.CenterCrop(resolution)])
    out = np.empty((len(chosen), resolution, resolution, 3), np.uint8)
    for i, path in enumerate(chosen):
        with Image.open(path) as im:
            out[i] = np.asarray(transform(im.convert("RGB")), np.uint8)
        if (i + 1) % 64 == 0 or i + 1 == len(chosen):
            print(f"  decoded {i + 1}/{len(chosen)}", end="\r", flush=True)
    print()

    meta = {
        "source_kind": "images",
        "source": str(root),
        "pool_size": len(files),
        "n_groups": len(groups),
        "sampling": "stratified-by-subfolder" if len(groups) > 1 else "flat-random",
        "transform": f"Resize({resize_to}) -> CenterCrop({resolution})",
        "crop_pct": crop_pct,
        "geometry_exact": True,
        "files": [p.relative_to(root).as_posix() for p in chosen],
    }
    return out, meta


# -----------------------------------------------------------------------------------------
# Source B: pre-decoded training cache (fallback)
# -----------------------------------------------------------------------------------------
def discover_caches(cache_dir: Path) -> dict[str, list[int]]:
    """List the pre-decoded caches present, grouped by split.

    Args:
        cache_dir: Directory holding the generated caches.

    Returns:
        Mapping of split name to the sorted resolutions available for it.
    """
    found: dict[str, list[int]] = defaultdict(list)
    if not Path(cache_dir).is_dir():
        return {}
    for p in sorted(Path(cache_dir).glob("*_x.npy")):
        parts = p.stem.rsplit("_", 2)       # <split>_<res>_x
        if len(parts) == 3 and parts[2] == "x" and parts[1].isdigit():
            found[parts[0]].append(int(parts[1]))
    return {k: sorted(v) for k, v in sorted(found.items())}


def build_from_cache(cache_dir: Path, split: str, cache_res: int, resolution: int,
                     n: int, seed: int, *, crop_pct: float = DEFAULT_CROP_PCT,
                     match_eval_geometry: bool = True,
                     allow_eval_split: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """Select a calibration set from a pre-decoded uint8 cache.

    GEOMETRY
    --------
    A training cache is not a resized copy of an evaluation image. The two transforms differ in
    field of view, not only in detail:

        training cache : resize short side to R, centre-crop R   -> 100% of the short side
        evaluation     : resize short side to E/p, centre-crop E -> p of the short side

    With the default crop ratio the model sees the central 87.5% at inference, while a cached
    training image holds the full short side. Feeding the latter straight to the quantiser
    would present objects at a systematically smaller scale than the model ever encounters,
    shifting exactly the activation magnitudes the scales are derived from.

    With match_eval_geometry the cached image is therefore centre-cropped to the evaluation
    field of view first, then resized to the target. The geometry then matches inference, at
    the cost of upsampling: the images are softer than true evaluation inputs. That is a
    documented compromise, recorded in the provenance, and preferable to a silent scale
    mismatch. Prefer a raw image directory whenever one is available.

    Args:
        cache_dir: Directory holding the generated caches.
        split: Split to sample from. Must be a training split unless overridden.
        cache_res: Resolution of the cache to read.
        resolution: Target resolution, matching the ONNX graph.
        n: Number of images to select.
        seed: Fixed seed, so the selection is reproducible.
        crop_pct: Evaluation centre-crop ratio.
        match_eval_geometry: Crop to the evaluation field of view before resizing.
        allow_eval_split: Permit sampling from an evaluation split.

    Returns:
        uint8 NHWC images and provenance metadata.

    Raises:
        CalibrationError: If the cache is absent, malformed, or an evaluation split is
            requested without the override.
    """
    import torch
    import torch.nn.functional as F

    cache_dir = Path(cache_dir).expanduser().resolve()
    x_path = cache_dir / f"{split}_{cache_res}_x.npy"
    y_path = cache_dir / f"{split}_{cache_res}_y.npy"

    if split.lower() in EVAL_SPLITS and not allow_eval_split:
        raise CalibrationError(
            f"refusing to calibrate from the {split!r} split.\n"
            f"  Calibration images must come from TRAINING data. Deriving quantisation scales\n"
            f"  from the split that accuracy is reported on leaks it into the quantised model\n"
            f"  and inflates every INT8 accuracy figure.\n"
            f"  Available: {discover_caches(cache_dir)}\n"
            f"  Override with --allow-eval-split only if you intend to report that limitation.")

    if not x_path.exists():
        raise CalibrationError(
            f"no cache at {x_path}\n  available: {discover_caches(cache_dir)}")

    images = np.load(x_path, mmap_mode="r")
    if images.ndim != 4 or images.shape[3] != 3 or images.dtype != np.uint8:
        raise CalibrationError(f"expected uint8 NHWC, found {images.dtype} {images.shape}")
    if images.shape[1] != cache_res:
        raise CalibrationError(
            f"{x_path.name} holds {images.shape[1]}px images, not {cache_res}px")

    # Labels let the selection stratify by class exactly, rather than by directory name.
    labels = np.load(y_path) if y_path.exists() else None
    if labels is not None and len(labels) != len(images):
        raise CalibrationError(f"{len(images)} images but {len(labels)} labels")

    if labels is not None:
        idx = stratified_indices(labels, n, seed)
        n_groups = int(len(np.unique(labels[idx])))
        sampling = "stratified-by-class"
    else:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(images), size=min(n, len(images)), replace=False))
        n_groups = None
        sampling = "random (no label file alongside the cache)"

    selected = np.ascontiguousarray(images[idx])

    # ---- geometry reconciliation ----
    crop_from = cache_res
    if match_eval_geometry:
        # Reproduce the evaluation field of view: the central crop_pct of the cached square.
        crop_from = int(round(cache_res * crop_pct))
        offset = (cache_res - crop_from) // 2
        selected = selected[:, offset:offset + crop_from, offset:offset + crop_from, :]

    upsample = resolution / crop_from
    if crop_from != resolution:
        # Bicubic with antialiasing, matching the interpolation the evaluation transform uses,
        # so the resampling itself does not introduce a further difference.
        tensor = torch.from_numpy(selected).permute(0, 3, 1, 2).float()
        tensor = F.interpolate(tensor, size=(resolution, resolution), mode="bicubic",
                               align_corners=False, antialias=True)
        selected = (tensor.clamp(0, 255).round().to(torch.uint8)
                    .permute(0, 2, 3, 1).contiguous().numpy())

    transform = (f"cache {split}@{cache_res}px"
                 + (f" -> CenterCrop({crop_from}) [eval FOV {crop_pct:.3f}]"
                    if match_eval_geometry and crop_from != cache_res else "")
                 + (f" -> Resize({resolution}, bicubic, antialias)"
                    if crop_from != resolution else ""))

    meta = {
        "source_kind": "cache",
        "source": str(x_path),
        "split": split,
        "cache_res": cache_res,
        "pool_size": int(len(images)),
        "n_groups": n_groups,
        "sampling": sampling,
        "transform": transform,
        "crop_pct": crop_pct,
        "match_eval_geometry": match_eval_geometry,
        "upsample_factor": round(upsample, 4),
        # Not exact: the cached image was already resampled once at cache-build time, so this
        # set carries one more resampling step than a true evaluation input.
        "geometry_exact": False,
        "indices": idx.tolist(),
        "limitation": (
            f"Built from a pre-decoded {cache_res}px training cache rather than raw images. "
            f"The evaluation field of view is reproduced, but the images are upsampled "
            f"{upsample:.2f}x and are therefore softer than true {resolution}px evaluation "
            f"inputs. Report this when quoting INT8 accuracy."),
    }
    return selected, meta


# -----------------------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    """Build the frozen calibration set from the command line.

    Args:
        argv: Command-line arguments. None reads sys.argv.

    Returns:
        Process exit status.
    """
    import argparse
    import sys

    from edgexbench.core.paths import get_paths

    ap = argparse.ArgumentParser(
        prog="python -m edgexbench.export.calibration",
        description="Build the frozen INT8 calibration set shared by every export target.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--task", default="classification")
    ap.add_argument("--res", type=int, default=224,
                    help="target resolution; must match the ONNX input resolution")
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--crop-pct", type=float, default=DEFAULT_CROP_PCT,
                    help="evaluation centre-crop ratio defining the field of view")

    src = ap.add_argument_group("source (exactly one)")
    src.add_argument("--images-dir", type=Path, default=None,
                     help="dataset root of raw images; PREFERRED, reproduces eval geometry")
    src.add_argument("--cache-dir", type=Path, default=None,
                     help="directory of pre-decoded uint8 caches; fallback when raw images "
                          "are unavailable")

    cache = ap.add_argument_group("cache source options")
    cache.add_argument("--split", default="train",
                       help="cache split to sample from; keep this on a training split")
    cache.add_argument("--cache-res", type=int, default=None,
                       help="resolution of the cache to read; inferred when only one exists")
    cache.add_argument("--no-match-geometry", action="store_true",
                       help="resize the cached square directly instead of first cropping to "
                            "the evaluation field of view (not recommended)")
    cache.add_argument("--allow-eval-split", action="store_true",
                       help="permit sampling from a validation or test split; this leaks the "
                            "evaluation set into the quantised model")

    ap.add_argument("--list", action="store_true",
                    help="list the caches available under --cache-dir and exit")
    ap.add_argument("--force", action="store_true",
                    help="regenerate, invalidating every INT8 artefact already built from it")
    args = ap.parse_args(argv)

    if args.list:
        if not args.cache_dir:
            ap.error("--list requires --cache-dir")
        found = discover_caches(args.cache_dir)
        print(f"caches under {args.cache_dir}:")
        for split, resolutions in found.items():
            marker = "  (evaluation split - not a valid calibration source)" \
                if split.lower() in EVAL_SPLITS else ""
            print(f"  {split:10s} {resolutions}{marker}")
        if not found:
            print("  (none)")
        return 0

    if bool(args.images_dir) == bool(args.cache_dir):
        ap.error("supply exactly one of --images-dir or --cache-dir")

    paths = get_paths()
    out_npy, out_json = calibration_paths(paths, args.task, args.res)

    if out_npy.exists() and not args.force:
        meta = json.loads(out_json.read_text()) if out_json.exists() else {}
        print(f"calibration set already present: {out_npy}")
        print(f"  {meta.get('n')} images @ {meta.get('res')}px  seed={meta.get('seed')}  "
              f"sha256[:16]={meta.get('sha256_16')}")
        print("  --force regenerates it, which INVALIDATES every INT8 artefact built from it")
        return 0

    # ---- build ----
    if args.images_dir:
        print(f"scanning {args.images_dir} ...")
        data, source_meta = build_from_images(args.images_dir, args.res, args.n, args.seed,
                                              args.crop_pct)
    else:
        found = discover_caches(args.cache_dir)
        available = found.get(args.split, [])
        cache_res = args.cache_res
        if cache_res is None:
            if len(available) == 1:
                cache_res = available[0]
            elif not available:
                print(f"no {args.split!r} cache under {args.cache_dir}\n  available: {found}",
                      file=sys.stderr)
                return 2
            else:
                print(f"several {args.split!r} caches exist {available}; choose one with "
                      f"--cache-res", file=sys.stderr)
                return 2
        print(f"reading {args.split}@{cache_res}px cache from {args.cache_dir} ...")
        try:
            data, source_meta = build_from_cache(
                args.cache_dir, args.split, cache_res, args.res, args.n, args.seed,
                crop_pct=args.crop_pct,
                match_eval_geometry=not args.no_match_geometry,
                allow_eval_split=args.allow_eval_split)
        except CalibrationError as exc:
            print(f"\n{exc}\n", file=sys.stderr)
            return 2

    # ---- freeze ----
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, data)
    sha = hashlib.sha256(data.tobytes()).hexdigest()[:16]
    meta = {"task": args.task, "res": args.res, "n": int(len(data)), "seed": args.seed,
            "dtype": "uint8", "layout": "NHWC",
            "value_range": "[0,255] raw pixels, not normalised",
            "sha256_16": sha, **source_meta}
    out_json.write_text(json.dumps(meta, indent=2))

    print(f"\nwrote {out_npy}")
    print(f"  {meta['n']} images @ {args.res}px  "
          f"({meta['sampling']}, {meta.get('n_groups')} groups)")
    print(f"  transform : {meta['transform']}")
    print(f"  sha256[:16]={sha}   {out_npy.stat().st_size / 2**20:.1f} MB")

    if not meta.get("geometry_exact", True):
        upsample = meta.get("upsample_factor", 1.0)
        severity = "MATERIAL" if upsample >= UPSAMPLE_WARN_THRESHOLD else "minor"
        print(f"\n  LIMITATION ({severity}): {meta['limitation']}")
        if upsample >= UPSAMPLE_WARN_THRESHOLD:
            print(f"  An upsample of {upsample:.2f}x is large. If raw images become available, "
                  f"rebuild from them.")

    print("\nThis is now the frozen calibration set for every target on this task.")
    print("Commit it now, before compiling anything:")
    print(f"  git add -f {out_npy} {out_json}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())