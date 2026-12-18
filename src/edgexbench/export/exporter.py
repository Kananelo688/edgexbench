#!/usr/bin/env python3
"""
FILENAME:       src/edgexbench/export/exporter.py
DESCRIPTION:    Entry point for the export engine. One invocation takes trained checkpoints all
                the way to a deployable artefact for one hardware target: ONNX export if absent,
                then that target's conversion, quantisation and compilation chain.
                Work already done is skipped, every compiler transcript is retained beside the
                artefact it produced, and a model that fails to compile is recorded as a result
                rather than dropped, because on fixed-function hardware a refusal is itself the
                finding.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-14
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from edgexbench.core.paths import ensure_dir, get_paths
from edgexbench.core.results import atomic_write_text
from edgexbench.export.base import STATUS_STOPPED, ToolchainError, run_export, summarise
from edgexbench.export.calibration import CalibrationError, load_calibration
# from edgexbench.export.onnx_stage import DEFAULT_BATCH, DEFAULT_OPSET, ensure_onnx
from edgexbench.export.targets import (DESCRIPTIONS, all_names, available_targets, get_target,
                                       resolve_name)



DEFAULT_OPSET = 13
DEFAULT_BATCH = 1
# from edgexbench.export.onnx_stage import DEFAULT_BATCH, DEFAULT_OPSET, ensure_onnx
def build_parser() -> argparse.ArgumentParser:
    """Define the command-line interface.

    Returns:
        The configured parser.
    """
    targets = "\n".join(f"    {k:8s} {v}" for k, v in DESCRIPTIONS.items())
    ap = argparse.ArgumentParser(
        prog="python -m edgexbench.export.exporter",
        description=f"Export trained checkpoints to a hardware target.\n\nTargets:\n{targets}",
        formatter_class=argparse.RawDescriptionHelpFormatter)

    ap.add_argument("--target", required=True, choices=all_names(), metavar="TARGET",
                    help=f"one of: {', '.join(available_targets())} (aliases accepted)")
    ap.add_argument("--task", default="classification")
    ap.add_argument("--only", nargs="*", metavar="MODEL",
                    help="restrict the run to these model names")
    ap.add_argument("--force", nargs="*", default=[], metavar="MODEL",
                    help="rebuild these models even when an artefact exists")
    
    ap.add_argument("--force-all", action="store_true", help="rebuild everything")

    # No choices= here: the valid stage names depend on the target, which argparse cannot see.
    # The list is checked against the resolved target below, which also lets the error name the
    # stages that target actually has.
    ap.add_argument("--stop", metavar="STAGE", default=None,
                    help="stop after this stage instead of building a binary, retaining the "
                         "intermediate so a later run can carry it on - possibly under a "
                         "different toolchain. 'onnx' works for every target; the rest are "
                         "target-specific (tpu: onnx2tf, quantize). Omit to run the whole chain.")



    onnx = ap.add_argument_group("ONNX stage")
    onnx.add_argument("--opset", type=int, default=DEFAULT_OPSET,
                      help="ONNX opset; raised automatically for architectures that need it")
    onnx.add_argument("--batch", type=int, default=DEFAULT_BATCH,
                      help="static batch size baked into the graph")
    onnx.add_argument("--res", type=int, default=None,
                      help="override the resolution recorded in the checkpoint")
    onnx.add_argument("--dynamic-batch", action="store_true",
                      help="symbolic batch dimension; NOT supported by Edge TPU or Hailo")
    onnx.add_argument("--no-verify", action="store_true",
                      help="skip the PyTorch/ONNX parity check (not recommended)")
    onnx.add_argument("--force-onnx", action="store_true",
                      help="re-export the ONNX graphs even when present")
    

    calib = ap.add_argument_group("calibration")
    calib.add_argument("--calib", type=Path, default=None,
                       help="alternative calibration .npy, for a sensitivity study")
    calib.add_argument("--calib-n", type=int, default=None,
                       help="use at most this many calibration images")

    hailo = ap.add_argument_group("hailo options")
    hailo.add_argument("--optimization-level", type=int, default=-100, choices=[0, 1, 2, 3, 4],
                       help="Hailo optimisation effort; higher is slower to compile")
    hailo.add_argument("--compression-level", type=int, default=0, choices=[0, 1, 2, 3,4,5],
                       help="Hailo compression effort; higher is more aggressive 4-bit quantization")
    hailo.add_argument("--alls", type=Path, default=None,
                       help="extra Hailo model-script lines to append")
    hailo.add_argument("--no-simplify", action="store_true",
                       help="parse the original graph instead of simplifying it first")
    hailo.add_argument("--hw-arch", default="hailo8",
                       choices=["hailo8", "hailo8l", "hailo8r", "hailo15h"],
                       help="Hailo device architecture; a binary for one does not suit another")

    jetson = ap.add_argument_group("jetson options")
    jetson.add_argument("--precision", choices=["int8", "fp16", "fp32"], default="int8",
                        help="TensorRT build precision")
    jetson.add_argument("--workspace-mb", type=int, default=2048,
                        help="tactic-search scratch space, not the engine's runtime memory")

    ap.add_argument("--keep-intermediate", action="store_true",
                    help="retain intermediates for debugging")
    ap.add_argument("--debug", action="store_true",
                    help="read debug checkpoints and write to debug directories")
    ap.add_argument("--dry-run", action="store_true",
                    help="check the toolchain, list what would be built, and stop")
    return ap


def target_options(args: argparse.Namespace) -> dict[str, Any]:
    """Collect the target-specific options from parsed arguments.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Mapping consumed by a target through ExportContext.option.
    """
    return {
        "optimization_level": args.optimization_level,
        "alls": args.alls,
        "no_simplify": args.no_simplify,
        "workspace_mb": args.workspace_mb,
        "precision": args.precision,
    }


def write_manifest(paths, target_name: str, task: str, args: argparse.Namespace,
                   toolchain: dict[str, Any], calibration_meta: dict[str, Any],
                   rows: Sequence[dict[str, Any]]) -> Path:
    """Record what this run did, beside the artefacts it produced.

    The manifest is what makes a set of binaries interpretable months later: which toolchain
    versions produced them, which calibration bytes they were quantised with, and which models
    refused to build.

    Args:
        paths: Resolved project layout.
        target_name: Target identifier.
        task: Task identifier.
        args: Parsed command-line arguments.
        toolchain: Detected toolchain description.
        calibration_meta: Provenance of the calibration set.
        rows: Results rows from the run.

    Returns:
        Path of the manifest written.
    """
    out_dir = ensure_dir(paths.binary_dir(target_name, task))
    manifest = {
        "target": target_name,
        "task": task,
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "toolchain": toolchain,
        "calibration": calibration_meta,
        "options": {k: str(v) for k, v in vars(args).items()},
        "models_built": [r["model"] for r in rows if r["status"] == "completed"],
        # A model halted at a stage boundary is listed apart from one the toolchain refused,
        # so a manifest from a staged run cannot be read as a sweep of failures.
        "models_stopped": {r["model"]: r.get("stage_output", "")
                           for r in rows if r["status"] == STATUS_STOPPED},
        "models_failed": {r["model"]: r["error"] for r in rows
                          if r["status"] not in ("completed", STATUS_STOPPED)},
    }
    path = out_dir / "run_manifest.json"
    atomic_write_text(path, json.dumps(manifest, indent=2, default=str))
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the export engine for one target.

    Args:
        argv: Command-line arguments. None reads sys.argv.

    Returns:
        Process exit status: 0 when every model built, non-zero otherwise.
    """
    args = build_parser().parse_args(argv)
    paths = get_paths()
    task = args.task
    target_name = resolve_name(args.target)

    # External architectures must be registered before any checkpoint referring to one can be
    # rebuilt for the ONNX stage.
    try:
        from edgexbench.models.external import register_all
        register_all()
    except ImportError:
        pass

    kwargs: dict[str, Any] = {}
    if target_name == "jetson":
        kwargs["precision"] = args.precision
    if target_name == "hailo":
        kwargs["hw_arch"] = args.hw_arch
    if target_name == "tpu":
        # The target needs this before check_toolchain runs: which tools are mandatory depends
        # on which stages this invocation will actually reach.
        kwargs["stop_after"] = args.stop
    target = get_target(target_name, **kwargs)

    print(f"edgexbench export engine")
    print(f"  target : {target.name}  ({target.description})")
    print(f"  task   : {task}")
    note = target.host_note()
    if note:
        print(f"  host   : {note}")

    # ---- validate --stop against the stages this target declares ----
    # A target that has not decomposed its chain declares none, and is refused rather than
    # silently ignoring the flag: an option that appears to work and does nothing would leave
    # a half-finished sweep looking like a finished one.
    stop_after: str | None = None
    if args.stop:
        allowed = ("onnx",) + tuple(target.stages)
        if args.stop not in allowed:
            if not target.stages:
                print(f"\n--stop {args.stop!r}: target {target.name!r} has not declared stage "
                      f"boundaries, so only 'onnx' can be stopped at.\n", file=sys.stderr)
            else:
                print(f"\n--stop {args.stop!r} is not a stage of target {target.name!r}. "
                      f"Stages: {', '.join(allowed)}\n", file=sys.stderr)
            return 2
        stop_after = None if args.stop == "onnx" else args.stop
        print(f"  stop   : after '{args.stop}' (intermediates retained)")

    # ---- toolchain check, before any expensive work ----
    try:
        toolchain = target.check_toolchain()
    except ToolchainError as exc:
        print(f"\nTOOLCHAIN ERROR\n{exc}\n", file=sys.stderr)
        return 2
    print(f"  tools  : {toolchain}")

    # ---- stage 1: ONNX, shared by every target ----

    # The graphs are resolved from disk first. Importing the export stage pulls in torch, which
    # is absent on a device that only compiles - the Jetson builds engines from graphs exported
    # elsewhere and has no reason to carry a training stack. The stage is therefore imported
    # only when something actually needs exporting.
    suffix = "_debug" if args.debug else ""
    onnx_dir = paths.checkpoint_dir("onnx", task + suffix)
    existing = sorted(onnx_dir.glob("*.onnx")) if onnx_dir.is_dir() else []
    if args.only:
        wanted = set(args.only)
        existing = [g for g in existing if g.stem in wanted]

    ckpt_dir = paths.checkpoint_dir("pytorch", task + suffix)
    checkpoints = (sorted(p for p in ckpt_dir.glob("*.pt")
                          if not p.name.endswith(".resume.pt")) if ckpt_dir.is_dir() else [])
    if args.only:
        checkpoints = [p for p in checkpoints if p.stem in set(args.only)]
    missing = [p.stem for p in checkpoints if p.stem not in {g.stem for g in existing}]

    if missing or args.force_onnx:
        try:
            from edgexbench.export.onnx_stage import ensure_onnx
        except ImportError as exc:
            print(f"\nONNX export is needed for {missing or 'a forced re-export'} but the "
                  f"export stage cannot be imported here: {exc}\n"
                  f"  This host has no training stack. Export the graphs on a machine that "
                  f"does, then copy checkpoint/onnx/{task}/ across.", file=sys.stderr)
            return 2
        try:
            graphs = ensure_onnx(
                paths, task, only=args.only,
                # Without --only, forcing meant forcing an empty list, so --force-onnx on its
                # own silently re-exported nothing. Every discovered checkpoint is the correct
                # default scope for a flag whose help says "even when present".
                force=((args.only or [p.stem for p in checkpoints])
                       if args.force_onnx else []),
                opset=args.opset, batch=args.batch, resolution=args.res,
                dynamic_batch=args.dynamic_batch, verify=not args.no_verify, debug=args.debug)
        except Exception as exc:
            print(f"\nONNX stage failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
    else:
        graphs = existing
        print(f"\n--- ONNX stage ({task}) ---")
        print(f"  {len(graphs)} graphs already present; nothing to export")

    if not graphs:
        print(f"no ONNX graphs under {onnx_dir}", file=sys.stderr)
        return 2

    # The ONNX stage is shared by every target, so stopping after it is handled here rather
    # than inside one. Calibration is not loaded: nothing downstream of this point runs.
    if args.stop == "onnx":
        print(f"\n  stopped after 'onnx': {len(graphs)} graph(s) under {onnx_dir}")
        return 0

    # ---- calibration ----
    calibration = None
    calibration_meta: dict[str, Any] = {}
    if target.needs_calibration:
        # Every graph in a sweep must share one resolution for a single calibration set to
        # serve them all; a mixed sweep is split by the caller.
        resolutions = set()
        for graph in graphs:
            sidecar = graph.with_suffix(".json")
            if sidecar.exists():
                resolutions.add(int(json.loads(sidecar.read_text()).get("res") or 0))
        resolutions.discard(0)
        if len(resolutions) > 1:
            print(f"\nmodels span several resolutions {sorted(resolutions)}; run them "
                  f"separately with --only so one calibration set applies to each",
                  file=sys.stderr)
            return 2
        resolution = resolutions.pop() if resolutions else (args.res or 224)
        try:
            calibration, calibration_meta = load_calibration(
                paths, task, resolution, limit=args.calib_n, override=args.calib)
        except CalibrationError as exc:
            print(f"\nCALIBRATION ERROR\n{exc}\n", file=sys.stderr)
            return 2
        print(f"\n  calibration: {calibration_meta['n_used']} images @ {resolution}px  "
              f"sha256[:16]={calibration_meta['sha256_16_used']}")

    if args.dry_run:
        print(f"\n  would convert {len(graphs)} graphs: {[g.stem for g in graphs]}")
        print("  (dry run — stopping here)")
        return 0

    # ---- stage 2: target conversion ----
    options = target_options(args)
    options["_toolchain"] = toolchain
    force = [g.stem for g in graphs] if args.force_all else args.force

    rows = run_export(target, graphs, paths, task, calibration, calibration_meta, options,
                      force=force, keep_intermediate=args.keep_intermediate,
                      stop_after=stop_after)

    manifest = write_manifest(paths, target.name, task, args, toolchain, calibration_meta, rows)
    status = summarise(rows, target, paths, task)
    print(f"  manifest  : {manifest}")

    # A per-target deployability summary, which is the point of the exercise for the
    # accelerator targets.
    mapped = [r for r in rows if r.get("tpu_frac") is not None]
    if mapped:
        print("\nEdge TPU operation mapping:")
        for r in sorted(mapped, key=lambda r: r["tpu_frac"]):
            print(f"  {r['model']:30s} {r['tpu_frac']:6.1%} on the accelerator "
                  f"({r.get('ops_tpu')}/{r.get('ops_total')} ops)")

    failures = [r for r in rows if r["status"] not in ("completed", STATUS_STOPPED)]
    if failures and target.name.startswith("hailo"):
        print("\nFailure stage breakdown:")
        for stage in ("[parse]", "[optimize]", "[compile]"):
            hit = [r["model"] for r in failures if stage in r["error"]]
            if hit:
                print(f"  {stage:12s} {hit}")
    return status


if __name__ == "__main__":
    sys.exit(main())