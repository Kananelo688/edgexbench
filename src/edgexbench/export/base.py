"""
FILENAME:       src/edgexbench/export/base.py
DESCRIPTION:    Pipeline framework shared by every export target. Owns model discovery, the
                "already built" decision, subprocess logging and the results ledger, so a target
                module contains only the conversion steps specific to its toolchain.
                Compiler output is treated as a result rather than diagnostics: the operation
                mapping an accelerator compiler reports is the direct measure of whether an
                architecture fits fixed-function hardware, so every log is retained on disk.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-14
"""

from __future__ import annotations
import importlib
import json
import os
import platform
import shutil
import subprocess
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from edgexbench.core.paths import Paths, ensure_dir
from edgexbench.core.results import (STATUS_COMPLETED, STATUS_FAILED, ResultsLayout,
                                     ResultsStore, atomic_write_text)

# Default timeout for an external compiler invocation. Accelerator compilers routinely take
# several minutes per model; a shorter limit would abort legitimate work.
COMPILE_TIMEOUT_S: int = 3600
ONNX2TF_SAMPLE_COUNT: int = 20
ONNX2TF_SAMPLE_SHAPE: tuple[int, int, int, int] = (ONNX2TF_SAMPLE_COUNT, 128, 128, 3)
ONNX2TF_SAMPLE_NAME: str = (f"calibration_image_sample_data_{ONNX2TF_SAMPLE_COUNT}x128x128x3_float32.npy")

# Characters of an exception message retained in the ledger. A compiler's reason for refusing a
# model is the finding, so the ledger must be readable on its own rather than as a pointer into
# logs/: these artefacts are reported, not merely debugged.
ERROR_CHARS: int = 2000

# Ledger status for a model whose chain was cut at a stage boundary by --stop. Distinct from
# STATUS_FAILED: nothing went wrong, and the next invocation resumes from the stage output.
# NOTE: belongs beside STATUS_COMPLETED and STATUS_FAILED in core/results.py; defined here so
# that adding staged execution touches one file.
STATUS_STOPPED: str = "stopped"


class ExportError(RuntimeError):
    """Raised when a conversion step fails or its toolchain is unusable."""


class ToolchainError(ExportError):
    """Raised when a target's toolchain is absent or incompatible with this host."""


class StageStop(Exception):
    """Raised by a target to end one model's conversion at a requested stage boundary.

    Deliberately not an ExportError. A stop is a successful partial run whose output is the
    input to a later invocation, possibly in a different environment: recording it as a failure
    would mark ten good SavedModels as refusals in the ledger that reports deployability.

    Attributes:
        stage: Name of the stage that completed.
        produced: Artefact the stage wrote, retained so the ledger can name the handoff.
    """

    def __init__(self, stage: str, produced: Path | None = None) -> None:
        """Record which stage completed and what it left behind.

        Args:
            stage: Name of the completed stage, as declared in ExportTarget.stages.
            produced: Path the stage wrote, or None when the stage produces nothing on disk.

        Returns:
            None.
        """
        super().__init__(f"stopped after stage '{stage}'")
        self.stage = stage
        self.produced = produced


# -----------------------------------------------------------------------------------------
# Toolchain probing
# -----------------------------------------------------------------------------------------
def have_command(name: str) -> bool:
    """Report whether an executable is on PATH.

    Args:
        name: Executable name.

    Returns:
        True when the executable can be found.
    """
    return shutil.which(name) is not None

def have_module(name: str) -> bool:
    """Report whether a Python module can be imported, without importing it.

    Probing rather than importing keeps a target's heavy dependencies out of the process when a
    different target is being run.

    NOTE: A package that is installed but broken - a binary extension built against a different
    NumPy or protobuf, say - passes this check and then fails mid-conversion. Use this only for
    dependencies whose import cannot fail; for anything load-bearing use import_or_none.

    Args:
        name: Fully qualified module name.

    Returns:
        True when the module is importable.
    """
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False

def module_version(name: str) -> str:
    """Report an installed module's version.

    Args:
        name: Module name.

    Returns:
        The version string, or "unavailable" when the module cannot be imported.
    """
    try:
        import importlib
        return getattr(importlib.import_module(name), "__version__", "unknown")
    except Exception:
        return "unavailable"

def import_or_none(name: str) -> tuple[Any | None, str]:
    """Import a module, returning it alongside any failure message.

        Distinct from have_module, which only locates a package without executing it. A package
        that is present but broken - a binary extension built against a different NumPy or
        protobuf, say - passes a find_spec check and then fails mid-conversion, after expensive
        earlier stages have run. The failure text is returned rather than discarded, because the
        underlying message names the real conflict and a generic "fails to import" does not.

        Args:
            name: Fully qualified module name.

        Returns:
            The imported module and an empty string, or None and the failure message.
    """
    try:
        return importlib.import_module(name), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300]


# -----------------------
# Logged subprocess execution
# -----------------------------------------------------------------------------------------
@dataclass
class CommandResult:
    """Outcome of one external command.

    Attributes:
        command: The argument vector that was executed.
        returncode: Process exit status.
        output: Combined standard output and standard error.
        seconds: Wall-clock duration.
        log_path: Where the transcript was written.
    """

    command: list[str]
    returncode: int
    output: str
    seconds: float
    log_path: Path | None = None

    @property
    def ok(self) -> bool:
        """Whether the command succeeded.

        Returns:
            True when the exit status was zero.
        """
        return self.returncode == 0

    def tail(self, chars: int = 1500) -> str:
        """Return the end of the transcript, for an error message.

        The end, not the beginning: a compiler announces its version first and its reason for
        refusing a model last, so a transcript truncated from the front discards the finding
        and keeps the banner.

        Args:
            chars: Maximum characters to return.

        Returns:
            The final portion of the output.
        """
        return self.output[-chars:].strip()


def run_logged(command: Sequence[str], log_path: Path, *,
               timeout: int = COMPILE_TIMEOUT_S,
               env: Mapping[str, str] | None = None,
               cwd: Path | None = None) -> CommandResult:
    """Execute an external command and write its full transcript to disk.

    The transcript is kept whether or not the command succeeded. A successful compiler run still
    reports which operations it accepted and which it pushed back to the host, and that split is
    the deployability result this pipeline exists to produce.

    Args:
        command: Argument vector.
        log_path: Destination for the transcript.
        timeout: Seconds before the command is abandoned.
        env: Environment overrides merged over the current environment.
        cwd: Working directory.

    Returns:
        The command outcome.
    """
    merged = {**os.environ, **(env or {})}
    started = time.perf_counter()
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                              env=merged, cwd=str(cwd) if cwd else None)
        code, output = proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired as exc:
        code = -1
        output = f"TIMEOUT after {timeout}s\n{exc.stdout or ''}{exc.stderr or ''}"
    except FileNotFoundError as exc:
        code, output = -1, f"executable not found: {exc}"
    elapsed = time.perf_counter() - started

    ensure_dir(log_path.parent)
    atomic_write_text(log_path,
                      f"$ {' '.join(command)}\n"
                      f"# exit={code}  seconds={elapsed:.1f}  host={platform.node()}\n"
                      f"# {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n{output}")
    return CommandResult(list(command), code, output, round(elapsed, 1), log_path)

def ensure_onnx2tf_sample_data(directory: Path, seed: int = 42) -> tuple[Path, bool]:
    """Provide onnx2tf's dummy test array so it never attempts a download.

    The content is synthetic and generated from a fixed seed, which makes it deterministic
    across machines. That is acceptable because the array feeds only onnx2tf's own accuracy
    self-check: it never reaches the converted weights, and the graphs this pipeline converts
    are statically shaped, so no shape inference depends on it. Conversion correctness is
    covered independently by the ONNX parity check upstream and the quantised-tensor
    inspection downstream.

    Args:
        directory: Directory onnx2tf will run in, where it looks for the file.
        seed: Seed for the synthetic contents.

    Returns:
        The file path, and whether this call created it.
    """

    ensure_dir(directory)
    path = directory / ONNX2TF_SAMPLE_NAME
    if path.exists():
        return path, False
    rng = np.random.default_rng(seed)
    np.save(path, rng.random(ONNX2TF_SAMPLE_SHAPE, dtype=np.float32))
    return path, True
# -----------------------------------------------------------------------------------------
# Per-model context
# -----------------------------------------------------------------------------------------
@dataclass
class ExportContext:
    """Everything one model's conversion needs.

    Attributes:
        model: Model identifier, the stem shared by every artefact.
        task: Task identifier.
        onnx_path: Source ONNX graph, already produced by the shared ONNX stage.
        onnx_meta: Sidecar metadata recorded when the graph was exported.
        out_dir: Directory for this target's artefacts.
        work_dir: Directory for intermediates, retained only with --keep-intermediate.
        log_dir: Directory for compiler transcripts.
        resolution: Input side length baked into the graph.
        calibration: uint8 NHWC calibration images, or None when the target needs none.
        calibration_meta: Provenance of the calibration set.
        paths: Resolved project layout.
        options: Target-specific command-line options.
        measurements: Observations accumulated as conversion proceeds. The driver merges these
            into the results row whether or not a later stage fails, so a model a compiler
            refuses still carries the characterisation of the graph that was built for it.
        stop_after: Name of the stage after which this model's conversion should end, or None
            to run the chain through. Set from --stop so that stages requiring incompatible
            toolchains can be run in separate environments against a shared intermediate.
    """

    model: str
    task: str
    onnx_path: Path
    onnx_meta: dict[str, Any]
    out_dir: Path
    work_dir: Path
    log_dir: Path
    resolution: int
    calibration: np.ndarray | None
    calibration_meta: dict[str, Any]
    paths: Paths
    options: dict[str, Any] = field(default_factory=dict)
    measurements: dict[str, Any] = field(default_factory=dict)
    stop_after: str | None = None

    def log_path(self, stage: str) -> Path:
        """Resolve the transcript path for one conversion stage.

        Args:
            stage: Stage identifier, for example "onnx2tf" or "edgetpu".

        Returns:
            Path of the transcript file.
        """
        return self.log_dir / f"{self.model}.{stage}.log"

    def work_path(self, name: str) -> Path:
        """Resolve a path for an intermediate artefact.

        Args:
            name: Filename or directory name.

        Returns:
            Path inside the working directory.
        """
        ensure_dir(self.work_dir)
        return self.work_dir / name

    def option(self, key: str, default: Any = None) -> Any:
        """Read a target-specific option.

        Args:
            key: Option name.
            default: Value when the option is unset.

        Returns:
            The option value.
        """
        return self.options.get(key, default)

    def measure(self, **values: Any) -> None:
        """Record observations that must survive a later failure.

        A target calls this as soon as a quantity is known rather than returning it at the end,
        because the end is not reached when a compiler refuses the model, and the quantity is
        still a result.

        Args:
            **values: Column names and values for the results row.

        Returns:
            None.
        """
        self.measurements.update(values)

    def stop_if(self, stage: str, produced: Path | None = None) -> None:
        """End this model's conversion when the caller asked to stop after this stage.

        Called by a target immediately after each stage it declares, so that the decision sits
        beside the artefact it protects rather than in the driver, which cannot see inside a
        target's chain.

        Args:
            stage: Name of the stage that has just completed.
            produced: Artefact the stage wrote, recorded in the ledger as the handoff point.

        Returns:
            None, when the chain should continue.

        Raises:
            StageStop: If stop_after names this stage.
        """
        if self.stop_after == stage:
            raise StageStop(stage, produced)


# -----------------------------------------------------------------------------------------
# Target interface
# -----------------------------------------------------------------------------------------
class ExportTarget(ABC):
    """One hardware backend's conversion chain.

    A target supplies the steps unique to its toolchain. Discovery, the skip rule, logging and
    the ledger are handled by the driver, so every target behaves identically from the outside.
    """

    #: Identifier used on the command line and as the binaries sub-directory.
    name: str = ""

    #: Extension marking a model as built. Its presence is the skip rule.
    artifact_suffix: str = ""

    #: Whether this target quantises and therefore needs calibration images.
    needs_calibration: bool = True

    #: Short description shown in the target listing.
    description: str = ""

    #: Stage boundaries this target can be stopped at, in chain order, for --stop. Empty means
    #: the chain has not been decomposed and --stop is rejected for this target rather than
    #: silently ignored: a flag that appears to work and does nothing is worse than an error.
    #: A target declares a stage only once it both calls ctx.stop_if after it and can resume
    #: from the artefact that stage leaves behind.
    stages: tuple[str, ...] = ()

    @abstractmethod
    def check_toolchain(self) -> dict[str, Any]:
        """Verify the toolchain is present and usable on this host.

        Called once before any model is processed, so a missing dependency fails immediately
        rather than after a long ONNX export.

        Returns:
            Mapping describing the detected toolchain, recorded in the run manifest.

        Raises:
            ToolchainError: If the toolchain is absent or cannot run here.
        """

    @abstractmethod
    def export(self, ctx: ExportContext) -> dict[str, Any]:
        """Convert one model, writing its artefact to ctx.out_dir.

        Args:
            ctx: Everything this model's conversion needs.

        Returns:
            Extra columns for the results row, such as operation-mapping statistics.

        Raises:
            ExportError: If any conversion step fails.
        """

    def artifact_path(self, ctx: ExportContext) -> Path:
        """Resolve the deliverable path for one model.

        Args:
            ctx: Export context.

        Returns:
            Path of the artefact whose presence marks the model as built.
        """
        return ctx.out_dir / f"{ctx.model}{self.artifact_suffix}"

    def host_note(self) -> str:
        """Describe any constraint on where this target may be built.

        Returns:
            A note shown before the run, empty when the target is host-agnostic.
        """
        return ""


# -----------------------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------------------
def host_info() -> dict[str, Any]:
    """Record the machine an artefact was built on.

    Some artefacts are only valid on the software stack that produced them, so this is
    load-bearing metadata rather than decoration.

    Returns:
        Mapping describing the host.
    """
    return {"host": platform.node(), "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def make_store(paths: Paths, target: str, task: str) -> ResultsStore:
    """Construct the ledger for one target and task.

    Args:
        paths: Resolved project layout.
        target: Target identifier.
        task: Task identifier.

    Returns:
        A store writing beside the target's artefacts.
    """
    out_dir = ensure_dir(paths.binary_dir(target, task))
    return ResultsStore(ResultsLayout(results_dir=out_dir, artifact_dir=out_dir,
                                      summary_name="export_log.csv",
                                      epochs_name="export_stages.csv"))


def abbreviate(text: str, limit: int = 400, head: int = 80) -> str:
    """Shorten a message while keeping both ends.

    A compiler message opens with its version banner and closes with its reason, so neither a
    leading nor a trailing slice alone is readable. Keeping both ends preserves which tool
    spoke and what it objected to.

    Args:
        text: Message to shorten.
        limit: Length above which the message is abbreviated.
        head: Characters retained from the start.

    Returns:
        The message, or a head and tail joined by an ellipsis marker.
    """
    if len(text) <= limit:
        return text
    return f"{text[:head]} […] {text[-(limit - head):]}"


def run_export(target: ExportTarget, models: Sequence[Path], paths: Paths, task: str,
               calibration: np.ndarray | None, calibration_meta: dict[str, Any],
               options: dict[str, Any], *, force: Sequence[str] = (),
               keep_intermediate: bool = False,
               stop_after: str | None = None) -> list[dict[str, Any]]:
    """Convert every pending model for one target.

    A failure in one model is recorded and the sweep continues: on fixed-function hardware a
    compile failure is an expected outcome for some architectures, and it is itself a result.

    Args:
        target: The backend to build for.
        models: ONNX graphs to convert.
        paths: Resolved project layout.
        task: Task identifier.
        calibration: uint8 NHWC calibration images, or None.
        calibration_meta: Provenance of the calibration set.
        options: Target-specific options.
        force: Model names to rebuild even when an artefact exists.
        keep_intermediate: Retain intermediate artefacts for debugging.
        stop_after: Stage name after which to end each model's conversion, or None to run the
            chain through. Must be one of target.stages; the caller validates it.

    Returns:
        One results row per model processed.
    """
    # Enforced here rather than at the command line: the point of stopping is to hand a stage's
    # output to a later invocation, and the work directory holds that output. Deleting it would
    # destroy exactly what the run was stopped to produce, and a forgotten flag should not be
    # able to cause that.
    if stop_after:
        keep_intermediate = True

    out_dir = ensure_dir(paths.binary_dir(target.name, task))
    work_dir = out_dir / "_work"
    log_dir = ensure_dir(out_dir / "logs")
    store = make_store(paths, target.name, task)

    forced = set(force)
    pending: list[Path] = []
    done: list[str] = []
    for onnx_path in models:
        stem = onnx_path.stem
        # artifact_path only reads model and out_dir, so a minimal context is enough to apply
        # the skip rule without parsing sidecars for models that will be skipped.
        probe = ExportContext(model=stem, task=task, onnx_path=onnx_path, onnx_meta={},
                              out_dir=out_dir, work_dir=work_dir, log_dir=log_dir,
                              resolution=0, calibration=None, calibration_meta={},
                              paths=paths, options=options)
        if stem in forced or not target.artifact_path(probe).exists():
            pending.append(onnx_path)
        else:
            done.append(stem)

    print(f"\n=== target: {target.name} | task: {task} ===")
    print(f"  onnx graphs  : {len(models)}")
    print(f"  already built: {len(done)} {done if done else ''}")
    print(f"  to build     : {len(pending)} {[p.stem for p in pending]}")

    rows: list[dict[str, Any]] = []
    for i, onnx_path in enumerate(pending, 1):
        stem = onnx_path.stem
        meta_path = onnx_path.with_suffix(".json")
        onnx_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        resolution = int(onnx_meta.get("res") or 0)

        ctx = ExportContext(model=stem, task=task, onnx_path=onnx_path, onnx_meta=onnx_meta,
                            out_dir=out_dir, work_dir=work_dir, log_dir=log_dir,
                            resolution=resolution, calibration=calibration,
                            calibration_meta=calibration_meta, paths=paths, options=options,
                            stop_after=stop_after)
        artifact = target.artifact_path(ctx)

        print(f"\n  [{i}/{len(pending)}] {stem}")
        row: dict[str, Any] = {"model": stem, "task": task, "target": target.name,
                               "status": STATUS_FAILED, "error": "",
                               "recipe_digest": onnx_meta.get("recipe_digest", ""),
                               "res": resolution, "source_onnx": str(paths.relative(onnx_path))}
        started = time.perf_counter()
        try:
            row.update(target.export(ctx))
            if not artifact.exists():
                raise ExportError(f"target reported success but {artifact.name} was not written")
            row["status"] = STATUS_COMPLETED
            row["artifact"] = str(paths.relative(artifact))
            row["artifact_mb"] = round(artifact.stat().st_size / 2 ** 20, 3)
            print(f"      built {artifact.name}  ({row['artifact_mb']} MB)")
        except StageStop as stop:
            # No artefact check and no cleanup: the chain was cut on purpose, and what the
            # stage wrote is the deliverable of this invocation.
            row["status"] = STATUS_STOPPED
            row["stopped_after"] = stop.stage
            row["stage_output"] = (str(paths.relative(stop.produced)) if stop.produced else "")
            where = stop.produced.name if stop.produced else "nothing on disk"
            print(f"      stopped after {stop.stage}  ->  {where}")
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:ERROR_CHARS]
            print(f"      FAILED: {abbreviate(row['error'], limit=600)}")
            if not isinstance(exc, ExportError):
                traceback.print_exc()
            # A partial artefact would be reported as built by the next run's skip rule.
            if artifact.exists():
                artifact.unlink()

        # Measurements taken before the failure point are evidence, not debris: a model the
        # compiler refuses still converted to a quantised graph whose tensor census belongs in
        # the ledger. setdefault lets a completed export's own return value take precedence.
        for key, value in ctx.measurements.items():
            row.setdefault(key, value)

        row["build_seconds"] = round(time.perf_counter() - started, 1)
        row.update(host_info())
        rows.append(row)

        # Written for failures too. The sidecar names the toolchain and calibration set that
        # produced the refusal, without which the refusal cannot be reproduced or cited.
        sidecar = {**row, "onnx_meta": onnx_meta, "calibration": calibration_meta,
                   "toolchain": options.get("_toolchain", {})}
        atomic_write_text(artifact.with_suffix(".json"),
                          json.dumps(sidecar, indent=2, default=str))
        store.record(row)

    if not keep_intermediate and work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    return rows


def summarise(rows: Sequence[Mapping[str, Any]], target: ExportTarget, paths: Paths,
              task: str) -> int:
    """Print the run summary and return a shell exit status.

    Args:
        rows: Results rows from the run.
        target: The backend that was built for.
        paths: Resolved project layout.
        task: Task identifier.

    Returns:
        0 when every model built, 1 otherwise.
    """
    print("\n" + "=" * 72)
    if not rows:
        print("nothing to build (already complete, or --dry-run). Use --force to rebuild.")
        return 0

    good = [r for r in rows if r["status"] == STATUS_COMPLETED]
    # A deliberate stop is counted apart from a refusal. Folding the two together would report
    # a successful staged run as a wall of failures and corrupt the deployability tally.
    held = [r for r in rows if r["status"] == STATUS_STOPPED]
    bad = [r for r in rows if r["status"] not in (STATUS_COMPLETED, STATUS_STOPPED)]

    tally = f"[{target.name}] built {len(good)}/{len(rows)}   failed: {len(bad)}"
    if held:
        tally += f"   stopped: {len(held)}"
    print(tally)

    for r in bad:
        print(f"  FAILED  {r['model']}: {abbreviate(r['error'])}")
    for r in good:
        if r.get("warning"):
            print(f"  WARN    {r['model']}: {r['warning']}")

    out_dir = paths.binary_dir(target.name, task)
    print(f"\n  artefacts : {out_dir}")
    print(f"  logs      : {out_dir / 'logs'}")
    print(f"  ledger    : {out_dir / 'export_log.csv'}")
    if held:
        stage = held[0].get("stopped_after", "?")
        print(f"\n  {len(held)} model(s) stopped after '{stage}'. Intermediates were retained "
              f"under {out_dir / '_work'}; re-run without --stop to carry them on.")
    if bad:
        print("\n  A compile failure is a deployability result, not missing data. The transcript "
              "in logs/ names the operation that stopped the compiler.")
    return 1 if bad else 0