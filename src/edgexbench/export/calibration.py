"""
FILENAME:       src/edgexbench/export/calibration.py
DESCRIPTION:    Loader for the frozen INT8 calibration set, plus the per-backend normalisation
                and layout conversions.
                Every backend quantises with its own algorithm, and that difference is a result
                worth reporting. What must not differ is the calibration DATA: otherwise a
                cross-platform accuracy comparison measures the sample rather than the hardware.
                The set is therefore chosen once, frozen on disk with a checksum, and loaded
                here by every target.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-14
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from edgexbench.core.paths import Paths

# ImageNet-1k channel statistics, matching the training recipe. Held in [0,1] space and scaled
# at use, because the calibration set stores raw uint8 pixels.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CalibrationError(RuntimeError):
    """Raised when the calibration set is missing, malformed, or the wrong resolution."""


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
            f"  build it first:\n"
            f"    python -m edgexbench.export.calibration --task {task} "
            f"--res {resolution} --images-dir datasets/<dataset>")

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
        # Taking a prefix is safe here only because the set was already built by a stratified
        # or random draw; it is not a fresh sample of a class-ordered dataset.
        data = data[:limit]

    meta = {**meta, "path": str(npy_path), "n_used": int(len(data)), "res": int(resolution),
            "sha256_16_used": hashlib.sha256(data.tobytes()).hexdigest()[:16]}
    return np.ascontiguousarray(data), meta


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
# Builder
# -----------------------------------------------------------------------------------------
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Directory names never sampled from. Calibrating on the split that accuracy is reported on
# would leak it into the quantised model.
EXCLUDED_DIRS = {"val", "val.x", "valid", "validation", "test", "testing"}

# A few hundred images is the usual recommendation across the vendor toolchains. Below about a
# hundred the activation ranges are noisy; above a thousand the computed scales barely move
# while calibration time grows linearly.
DEFAULT_N = 256


def build_calibration(images_dir: Path, out_npy: Path, resolution: int, n: int, seed: int,
                      crop_pct: float = 0.875) -> dict[str, Any]:
    """Select and decode a frozen calibration set from a dataset tree.

    Images are grouped by their containing directory and the quota is spread across those
    groups. On a class-structured dataset this guarantees every class contributes, which a
    uniform random draw of a few hundred images would not.

    Args:
        images_dir: Dataset root. May hold images directly or per-class sub-directories.
        out_npy: Destination array path.
        resolution: Output side length.
        n: Number of images to select.
        seed: Fixed seed, so the selection is reproducible.
        crop_pct: Centre-crop ratio; images are resized to resolution / crop_pct first.

    Returns:
        Provenance metadata describing the set.

    Raises:
        CalibrationError: If the directory holds no usable images.
    """
    from collections import defaultdict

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
    rng = np.random.default_rng(seed)
    keys = list(groups)
    total = sum(len(v) for v in groups.values())

    if n >= total:
        chosen = [f for k in keys for f in groups[k]]
    else:
        taken = {k: 0 for k in keys}
        remaining, active = n, [k for k in keys if groups[k]]
        # Repeated passes rather than one division: groups smaller than their quota exhaust
        # early and their unused allocation must be redistributed.
        while remaining > 0 and active:
            base, extra = divmod(remaining, len(active))
            # The remainder goes to randomly chosen groups; assigning by position would
            # systematically over-represent whichever classes sort first.
            bonus = (set(rng.choice(len(active), size=extra, replace=False).tolist())
                     if extra else set())
            progressed = False
            for idx, key in enumerate(list(active)):
                want = base + (1 if idx in bonus else 0)
                can = min(want, len(groups[key]) - taken[key])
                if can > 0:
                    taken[key] += can
                    remaining -= can
                    progressed = True
                if taken[key] >= len(groups[key]):
                    active.remove(key)
            if not progressed:
                break
        chosen = []
        for key in keys:
            if taken[key]:
                pick = rng.choice(len(groups[key]), size=taken[key], replace=False)
                chosen += [groups[key][i] for i in sorted(pick.tolist())]
        chosen = sorted(chosen)

    # Must match the inference preprocessing exactly: a different interpolation or crop ratio
    # shifts the activation histograms, and the resulting scales are wrong in a way that is
    # very hard to diagnose from accuracy alone.
    transform = T.Compose([T.Resize(int(round(resolution / crop_pct))),
                           T.CenterCrop(resolution)])
    out = np.empty((len(chosen), resolution, resolution, 3), np.uint8)
    for i, path in enumerate(chosen):
        with Image.open(path) as im:
            out[i] = np.asarray(transform(im.convert("RGB")), np.uint8)
        if (i + 1) % 64 == 0 or i + 1 == len(chosen):
            print(f"  decoded {i + 1}/{len(chosen)}", end="\r", flush=True)
    print()

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, out)
    meta = {
        "res": resolution, "n": int(len(out)), "seed": seed,
        "dtype": "uint8", "layout": "NHWC",
        "value_range": "[0,255] raw pixels, not normalised",
        "sha256_16": hashlib.sha256(out.tobytes()).hexdigest()[:16],
        "source": str(root), "pool_size": total, "n_groups": len(groups),
        "sampling": "stratified-by-subfolder" if len(groups) > 1 else "flat-random",
        "transform": f"Resize({int(round(resolution / crop_pct))}) -> CenterCrop({resolution})",
        "files": [str(p.relative_to(root).as_posix()) for p in chosen],
    }
    out_npy.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> int:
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
        description="Build the frozen INT8 calibration set shared by every export target.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--task", default="classification")
    ap.add_argument("--images-dir", type=Path, required=True,
                    help="dataset root; sub-directories are treated as groups to stratify over")
    ap.add_argument("--res", type=int, default=224,
                    help="must match the ONNX input resolution")
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--crop-pct", type=float, default=0.875)
    ap.add_argument("--force", action="store_true",
                    help="regenerate, invalidating every INT8 artefact already built from it")
    args = ap.parse_args(argv)

    paths = get_paths()
    out_npy, out_json = calibration_paths(paths, args.task, args.res)

    if out_npy.exists() and not args.force:
        meta = json.loads(out_json.read_text()) if out_json.exists() else {}
        print(f"calibration set already present: {out_npy}")
        print(f"  {meta.get('n')} images @ {meta.get('res')}px  seed={meta.get('seed')}  "
              f"sha256[:16]={meta.get('sha256_16')}")
        print("  --force regenerates it, which INVALIDATES every INT8 artefact built from it")
        return 0

    print(f"scanning {args.images_dir} ...")
    meta = build_calibration(args.images_dir, out_npy, args.res, args.n, args.seed,
                             args.crop_pct)
    print(f"\nwrote {out_npy}")
    print(f"  {meta['n']} images @ {meta['res']}px from {meta['n_groups']} groups "
          f"({meta['sampling']})")
    print(f"  sha256[:16]={meta['sha256_16']}  {out_npy.stat().st_size / 2**20:.1f} MB")
    print("\nThis is now the frozen calibration set for every target on this task.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())