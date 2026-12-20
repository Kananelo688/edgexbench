"""
FILENAME:       src/edgexbench/bench/benchmark.py
DESCRIPTION:    Command-line entry point for the benchmark sweep.

                One platform per invocation, because each platform's artefacts only execute on
                the machine that built them. Results are written to that platform's own
                directory and never shared with another's.

                --warmup and --iterations are the two flags that define the experiment, so they
                are hashed into a protocol digest written beside the results. Before any device
                is touched, this run's digest is compared against every protocol already
                recorded in the results tree; a mismatch stops the run and names the fields that
                differ. Latencies taken under different warm-up or iteration counts cannot be
                ranked against one another, and a study whose central question is whether
                rankings transfer across platforms cannot afford to find that out afterwards.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-20
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

from edgexbench.bench import telemetry
from edgexbench.bench.harness import BenchmarkError, enforce_protocol, run_sweep
from edgexbench.bench.runner import MeasurementProtocol, results_dir
from edgexbench.bench.runners import RUNNERS, build_runners, discover_artifacts

DEFAULT_BINARIES = Path("binaries")
DEFAULT_RESULTS = Path("results")
DEFAULT_VAL_CACHE = Path("datasets/ImageNet-100-Cache")

# Images cycled through during timing. Large enough that the working set does not sit entirely
# in cache, small enough to load quickly on a 4 GB board.
DEFAULT_POOL: int = 64


def load_image_pool(cache: Path, pool_size: int,
                    explicit: Path | None = None) -> tuple[np.ndarray, str]:
    """Load the uint8 NHWC image pool used for timing.

    The validation cache is not tracked by git and is copied to each device before a run, so the
    loader identifies the array it found by digest rather than trusting the filename. That
    digest goes into the protocol, which means a device benchmarked against a different copy of
    the validation data is flagged as incomparable rather than silently averaged in.

    Args:
        cache: Directory holding the validation .npy cache.
        pool_size: Number of images to keep for timing.
        explicit: A specific .npy file to use instead of searching the directory.

    Returns:
        A tuple of the uint8 NHWC pool and the digest of the source array.

    Raises:
        FileNotFoundError: If no usable array can be found.
        ValueError: If the array found is not uint8 NHWC.
    """
    if explicit is not None:
        candidates = [explicit]
    else:
        if not cache.is_dir():
            raise FileNotFoundError(
                f"{cache} does not exist. The validation cache is not tracked by git; copy it "
                f"to this device before benchmarking, or pass --val-images.")
        candidates = sorted(cache.glob("*.npy"))

    for path in candidates:
        try:
            array = np.load(path, mmap_mode="r")
        except (OSError, ValueError):
            continue
        # The images array is the only 4-D uint8 one in the cache; labels are 1-D integers.
        if array.ndim == 4 and array.dtype == np.uint8:
            take = min(pool_size, array.shape[0])
            pool = np.ascontiguousarray(array[:take])
            digest = hashlib.sha256(pool.tobytes()).hexdigest()[:16]
            print(f"  images   : {path} -> pool {pool.shape} sha256[:16]={digest}", flush=True)
            return pool, digest

    raise FileNotFoundError(
        f"no 4-D uint8 array found in {[str(p) for p in candidates]}. Expected the validation "
        f"image cache as uint8 NHWC; pass --val-images to name it explicitly.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build and parse the command line.

    Args:
        argv: Argument vector, defaulting to sys.argv[1:].

    Returns:
        The parsed namespace.

    Raises:
        SystemExit: On argument error, via argparse.
    """
    parser = argparse.ArgumentParser(
        description="Benchmark one platform's compiled models.",
        epilog="Warm-up and iteration counts define the experiment and are recorded with the "
               "results; a run whose protocol differs from results already present is refused.")

    parser.add_argument("--target", "--platform", dest="target", required=True,
                        choices=sorted(RUNNERS),
                        help="platform to benchmark; selects both artefacts and runner")
    parser.add_argument("--task", default="classification", help="task name (default: %(default)s)")

    protocol = parser.add_argument_group("measurement protocol (defines the experiment)")
    protocol.add_argument("--warmup", type=int, default=50,
                          help="inferences discarded before timing (default: %(default)s)")
    
    protocol.add_argument("--iterations", type=int, default=300,
                          help="timed inferences (default: %(default)s)")
    
    protocol.add_argument("--batch-size", type=int, default=1,
                          help="inferences per call (default: %(default)s)")
    
    protocol.add_argument("--clocks-fixed", action="store_true",
                          help="record that nvpmodel/jetson_clocks or the equivalent was applied")
    
    protocol.add_argument("--notes", default="", help="free text recorded with the run")
    
    protocol.add_argument("--allow-protocol-mismatch", action="store_true",
                          help="record results even though they are not comparable with those "
                               "already present; the override is written into every row")

    data = parser.add_argument_group("data and paths")
    
    data.add_argument("--binaries-root", type=Path, default=DEFAULT_BINARIES,
                      help="where the exporter wrote artefacts (default: %(default)s)")
    
    data.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS,
                      help="where results are written (default: %(default)s)")
    
    data.add_argument("--val-cache", type=Path, default=DEFAULT_VAL_CACHE,
                      help="validation .npy cache directory (default: %(default)s)")
    
    data.add_argument("--val-images", type=Path,
                      help="specific .npy of uint8 NHWC images, bypassing the search")
    
    data.add_argument("--pool", type=int, default=DEFAULT_POOL,
                      help="images cycled through during timing (default: %(default)s)")

    runtime = parser.add_argument_group("runtime")
    
    runtime.add_argument("--only", nargs="+", metavar="MODEL",
                         help="benchmark only these models")
    
    runtime.add_argument("--threads", type=int,
                         help="CPU runner thread count (default: all cores)")
    
    runtime.add_argument("--power-interval", type=float, default=0.05,
                         help="seconds between power samples (default: %(default)s)")
    
    runtime.add_argument("--no-power", action="store_true",
                         help="skip power sampling entirely.")
    
    runtime.add_argument("--list", action="store_true",
                         help="list the artefacts that would be benchmarked, then exit.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run one platform's benchmark sweep.

    Returns:
        0 on success, 1 when nothing could be benchmarked, 2 when the protocol clashes with
        results already recorded.

    Raises:
        None.
    """
    args = parse_args(argv)

    print("edgexbench benchmark")
    print(f"  target   : {args.target}")
    print(f"  task     : {args.task}")

    try:
        artifacts = discover_artifacts(args.binaries_root, args.target, args.task, args.only)
    except FileNotFoundError as exc:
        print(f"  {exc}", file=sys.stderr)
        return 1
    if not artifacts:
        print(f"  no artefacts found under {args.binaries_root / args.target / args.task}",
              file=sys.stderr)
        return 1

    if args.list:
        for name, path in artifacts.items():
            print(f"  {name:<34} {path}")
        return 0

    try:
        pool, pool_digest = load_image_pool(args.val_cache, args.pool, args.val_images)
    except (FileNotFoundError, ValueError) as exc:
        print(f"  {exc}", file=sys.stderr)
        return 1

    protocol = MeasurementProtocol(
        warmup=args.warmup,
        iterations=args.iterations,
        batch_size=args.batch_size,
        input_height=int(pool.shape[1]),
        input_width=int(pool.shape[2]),
        val_digest=pool_digest,
        val_n=int(pool.shape[0]),
        clocks_fixed=args.clocks_fixed or None,
        notes=args.notes,
    )
    print(f"  protocol : {protocol.describe()}")

    out_dir = results_dir(args.results_root, args.target, args.task)
    print(f"  results  : {out_dir}")

    try:
        overrides = enforce_protocol(protocol, args.results_root, args.allow_protocol_mismatch)
    except BenchmarkError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2

    if not args.clocks_fixed and args.target == "jetson":
        print("\n  WARNING: --clocks-fixed was not given. Without "
              "`sudo nvpmodel -m 0 && sudo jetson_clocks` the Orin Nano's clocks float and "
              "these latencies are not reproducible.\n", flush=True)

    configure = ((lambda _name, _path: {"threads": args.threads})
                 if args.target == "cpu" and args.threads else None)
    runners = build_runners(args.binaries_root, args.target, args.task, args.only, configure)

    sampler: Any = (telemetry.NullSampler("power sampling disabled by --no-power")
                    if args.no_power else telemetry.auto_sampler(args.target,
                                                                 args.power_interval))

    extra = {name: {"artifact_path": str(path),
                    "protocol_override": ";".join(overrides)[:300] if overrides else ""}
             for name, path in artifacts.items()}

    ledger = run_sweep(runners=runners, pool=pool, protocol=protocol, out_dir=out_dir,
                       platform=args.target, sampler=sampler, extra=extra)

    print(f"\n{'=' * 72}")
    print(f"  ledger   : {ledger}")
    print(f"  protocol : {out_dir / 'bench_protocol.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())