"""
FILENAME:       src/edgexbench/bench/runner.py
DESCRIPTION:    The measurement contract shared by every platform.

                This module defines what a benchmark run IS, before any platform implements one.
                It holds the Runner interface, the host/device split, the three-stage timing, the
                measurement protocol and its comparability check, and the resource-sampler
                interface. Nothing here imports a vendor runtime; the per-platform runners under
                bench/runners/ do that.

                Two invariants are enforced structurally rather than by convention, because both
                are claims the thesis makes and neither survives being left to discipline:

                  1. PRE- AND POST-PROCESSING RUN ON THE HOST ON EVERY PLATFORM, outside the
                     inference measurement window, including on accelerators able to do them
                     on-chip. The Edge TPU cannot, so no platform is permitted to, and the
                     comparison stays like-for-like. Runner.predict() is a template method: a
                     subclass supplies the three stages and cannot reorder them or fold
                     preprocessing into the device call.

                  2. EVERY MEASUREMENT CARRIES ITS PROTOCOL. Warm-up count, iteration count,
                     batch size, input geometry and validation set are hashed into a digest that
                     is written beside the numbers. Two result sets with different digests are
                     not comparable, and the harness refuses to treat them as though they were.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-20
"""

from __future__ import annotations

import abc
import hashlib
import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

# Fields that must agree before two result sets may be compared. Listed explicitly rather than
# derived from the dataclass so that adding a descriptive field to MeasurementProtocol does not
# silently invalidate every measurement already taken.
DIGEST_FIELDS: tuple[str, ...] = (
    "warmup",
    "iterations",
    "batch_size",
    "input_height",
    "input_width",
    "input_layout",
    "input_dtype",
    "pre_on_host",
    "post_on_host",
    "sync_each_iteration",
    "val_digest",
    "val_n",
)

# Name of the per-run protocol record dropped in each platform's results directory. The harness
# scans for these to detect a protocol change across platforms or across runs.
PROTOCOL_FILENAME: str = "bench_protocol.json"

DEFAULT_WARMUP: int = 50
DEFAULT_ITERATIONS: int = 300


# ---------------------------------------------------------------------------------------------
# Measurement protocol
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MeasurementProtocol:
    """The conditions under which a latency measurement was taken.

    A latency without its protocol is not a measurement, it is a number. Warm-up determines how
    much of the clock-ramp and cache-fill is excluded; iteration count determines the stability
    of the percentiles. Comparing a 100-iteration run against a 150-iteration run is comparing
    two different experiments, whether they are on one platform or two, and the digest exists so
    that this cannot happen silently.

    Attributes:
        warmup: Inferences discarded before timing begins.
        iterations: Timed inferences.
        batch_size: Inferences per call; 1 throughout, since the engines are built static.
        input_height: Input height in pixels.
        input_width: Input width in pixels.
        input_layout: Layout handed to Runner.predict, always NHWC.
        input_dtype: Dtype handed to Runner.predict, always uint8 — raw, undecoded pixels, so
            that every platform pays for its own preprocessing.
        pre_on_host: Whether preprocessing runs on the host. Always True; see module docstring.
        post_on_host: Whether postprocessing runs on the host. Always True.
        sync_each_iteration: Whether the device is drained around each inference. False would
            measure pipelined throughput rather than single-inference latency.
        val_digest: Digest of the validation set used for accuracy, empty for latency-only runs.
        val_n: Number of validation images.
        clocks_fixed: Whether nvpmodel/jetson_clocks or the platform equivalent was applied.
            Recorded but deliberately NOT part of the digest: it is a condition of the run to be
            reported, not a parameter that redefines the experiment.
        notes: Free text, not part of the digest.
    """

    warmup: int = DEFAULT_WARMUP
    iterations: int = DEFAULT_ITERATIONS
    batch_size: int = 1
    input_height: int = 224
    input_width: int = 224
    input_layout: str = "NHWC"
    input_dtype: str = "uint8"
    pre_on_host: bool = True
    post_on_host: bool = True
    sync_each_iteration: bool = True
    val_digest: str = ""
    val_n: int = 0
    clocks_fixed: bool | None = None
    notes: str = ""

    def digest(self) -> str:
        """Compute the comparability digest.

        Returns:
            First 16 hex characters of the SHA-256 over DIGEST_FIELDS.

        Raises:
            None.
        """
        payload = {name: getattr(self, name) for name in DIGEST_FIELDS}
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def differences(self, other: "MeasurementProtocol") -> dict[str, tuple[Any, Any]]:
        """Report which comparability fields differ from another protocol.

        Args:
            other: The protocol to compare against.

        Returns:
            Mapping of field name to (this value, other value) for every field that differs.
            Empty when the two are comparable.

        Raises:
            None.
        """
        return {name: (getattr(self, name), getattr(other, name))
                for name in DIGEST_FIELDS
                if getattr(self, name) != getattr(other, name)}

    def describe(self) -> str:
        """Render a one-line human summary.

        Returns:
            A short description suitable for a console banner.

        Raises:
            None.
        """
        return (f"warmup={self.warmup} iterations={self.iterations} batch={self.batch_size} "
                f"input={self.input_height}x{self.input_width} {self.input_layout}/"
                f"{self.input_dtype} digest={self.digest()}")

    def record(self, directory: Path) -> Path:
        """Write this protocol beside a platform's results.

        Args:
            directory: The platform's results directory.

        Returns:
            Path of the written record.

        Raises:
            OSError: If the file cannot be written.
        """
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / PROTOCOL_FILENAME
        payload = asdict(self) | {"digest": self.digest()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "MeasurementProtocol":
        """Read a protocol record written by record().

        Args:
            path: Path to a bench_protocol.json.

        Returns:
            The reconstructed protocol.

        Raises:
            OSError: If the file cannot be read.
            ValueError: If the file is not a usable protocol record.
        """
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc
        known = {f for f in cls.__dataclass_fields__}          # noqa: SLF001 - documented API
        return cls(**{k: v for k, v in payload.items() if k in known})


def scan_protocols(root: Path) -> dict[Path, MeasurementProtocol]:
    """Find every protocol record under a results tree.

    Used to detect, before a run starts, that an earlier run — on this platform or another — was
    taken under different conditions. A benchmark campaign spans days and several machines, so
    the mismatch this catches is the realistic one: a flag changed between sessions and nobody
    remembered.

    Args:
        root: Root of the results tree, e.g. results/.

    Returns:
        Mapping of record path to protocol, for every record that could be read. Unreadable
        records are skipped rather than raised on, since one corrupt file must not block a run.

    Raises:
        None.
    """
    found: dict[Path, MeasurementProtocol] = {}
    if not root.exists():
        return found
    for path in sorted(root.rglob(PROTOCOL_FILENAME)):
        try:
            found[path] = MeasurementProtocol.load(path)
        except (OSError, ValueError):
            continue
    return found


def check_comparability(protocol: MeasurementProtocol,
                        root: Path) -> list[tuple[Path, dict[str, tuple[Any, Any]]]]:
    """Compare a protocol against every protocol already recorded in a results tree.

    Args:
        protocol: The protocol about to be used.
        root: Root of the results tree.

    Returns:
        A list of (record path, differences) for every recorded protocol that is incomparable
        with this one, each difference as (value for this run, value already recorded). Empty
        when the campaign is internally consistent.

    Raises:
        None.
    """
    clashes = []
    for path, other in scan_protocols(root).items():
        diff = protocol.differences(other)
        if diff:
            clashes.append((path, diff))
    return clashes


def format_clashes(clashes: list[tuple[Path, dict[str, tuple[Any, Any]]]]) -> str:
    """Render a comparability failure in words.

    The raw tuples are (this run, recorded) and a reader cannot tell which is which from the
    values alone, so the warning spells it out. This message is what stands between a flag
    changed between sessions and a results table that silently mixes two experiments.

    Args:
        clashes: Output of check_comparability.

    Returns:
        A multi-line warning, or an empty string when there is nothing to report.

    Raises:
        None.
    """
    if not clashes:
        return ""
    lines = ["RESULTS WILL NOT BE COMPARABLE: this run's protocol differs from results already "
             "recorded."]
    for path, diff in clashes:
        lines.append(f"  against {path}:")
        for name, (mine, theirs) in sorted(diff.items()):
            lines.append(f"    {name}: this run {mine!r}, already recorded {theirs!r}")
    lines.append("  Re-run the earlier platforms with matching settings, or direct this run to "
                 "a different results root. Latencies taken under different protocols cannot "
                 "be ranked against one another.")
    return "\n".join(lines)


def results_dir(root: Path, platform: str, task: str) -> Path:
    """Resolve, and create, one platform's results directory.

    Platforms never share a results file. The exporter keeps each target's artefacts apart and
    the benchmark keeps each platform's numbers apart for the same reason: a single shared table
    invites a partial re-run to overwrite rows belonging to a machine that is not even powered
    on, and the loss is silent.

    Args:
        root: Results root, e.g. results/.
        platform: Platform name, matching the export target ("jetson", "tpu", "hailo", "cpu").
        task: Task name, e.g. "classification".

    Returns:
        The created directory, root/platform/task.

    Raises:
        OSError: If the directory cannot be created.
    """
    path = root / platform / task
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Timing:
    """Stage timings for one inference, in milliseconds.

    Four numbers are kept rather than one because the thesis compares accelerators whose
    preprocessing costs differ by an order of magnitude while their device times differ by less.
    Reporting only end-to-end latency would attribute a host-side cost to the accelerator.

    Attributes:
        pre_ms: Host preprocessing.
        sync_ms: Draining work queued before this inference. Charged to neither stage, and
            reported so that any gap between e2e and the sum of the stages is visible rather
            than absorbed.
        infer_ms: Device inference, bracketed by synchronisation.
        post_ms: Host postprocessing.
        e2e_ms: Measured total, not the sum of the stages.
    """

    pre_ms: float
    sync_ms: float
    infer_ms: float
    post_ms: float
    e2e_ms: float

    def as_row(self) -> dict[str, float]:
        """Render as ledger columns.

        Returns:
            Mapping of column name to value.

        Raises:
            None.
        """
        return asdict(self)


def _ms(start_ns: int, end_ns: int) -> float:
    """Convert a nanosecond interval to milliseconds.

    Args:
        start_ns: Start, from time.perf_counter_ns.
        end_ns: End, from time.perf_counter_ns.

    Returns:
        Elapsed milliseconds.

    Raises:
        None.
    """
    return (end_ns - start_ns) / 1e6


# ---------------------------------------------------------------------------------------------
# Runner description and specs
# ---------------------------------------------------------------------------------------------


@dataclass
class RunnerInfo:
    """What a runner actually loaded, as distinct from what was requested.

    A runtime that quietly falls back — an ONNX session landing on the CPU provider, a Hailo
    device that failed to open and left a host emulation path — produces numbers that look
    plausible and mean something else. This is recorded per model so the fallback is visible in
    the results rather than inferred afterwards from a suspicious latency.

    Attributes:
        platform: Platform name, matching the export target.
        device: The device actually in use, as the runtime reports it.
        backend: Runtime and version, e.g. "tensorrt 10.3.0".
        artifact: Path of the loaded artefact.
        artifact_sha: First 16 hex characters of the artefact's SHA-256, tying a measurement to
            the exact binary that produced it.
        artifact_bytes: Size of the artefact on disk.
        input_shape: Input shape the artefact expects.
        output_shape: Output shape the artefact produces.
        extra: Platform-specific fields, e.g. int8_layer_frac carried over from the export
            ledger, or the Edge TPU's mapped-operation fraction.
    """

    platform: str
    device: str = ""
    backend: str = ""
    artifact: str = ""
    artifact_sha: str = ""
    artifact_bytes: int = 0
    input_shape: tuple[int, ...] = ()
    output_shape: tuple[int, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        """Render as ledger columns, flattening `extra`.

        Returns:
            Mapping of column name to value.

        Raises:
            None.
        """
        row = {k: v for k, v in asdict(self).items() if k != "extra"}
        row["input_shape"] = "x".join(str(d) for d in self.input_shape)
        row["output_shape"] = "x".join(str(d) for d in self.output_shape)
        row.update(self.extra)
        return row


@dataclass(frozen=True)
class PreprocessSpec:
    """How raw uint8 pixels become the tensor a given artefact expects.

    The recipe is fixed across platforms — same resize, same crop, same normalisation — and only
    the final numeric form differs, because an Edge TPU graph wants quantised uint8 while a
    TensorRT engine wants normalised float. Holding the spec as data rather than as code inside
    each runner is what makes "the same preprocessing everywhere" checkable.

    Attributes:
        resize: Shorter-side resize before cropping, in pixels.
        crop: Centre-crop size, in pixels.
        mean: Per-channel mean, in 0-1 units, applied only when normalise is True.
        std: Per-channel standard deviation, in 0-1 units.
        normalise: Whether to scale to 0-1 and apply mean/std. False for quantised integer
            inputs, which take the raw uint8 values.
        layout: Layout the artefact expects, "NCHW" or "NHWC".
        dtype: Dtype the artefact expects.
    """

    resize: int = 256
    crop: int = 224
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    normalise: bool = True
    layout: str = "NCHW"
    dtype: str = "float32"


@dataclass(frozen=True)
class PostprocessSpec:
    """What the host must do to a raw output before it is a logit vector.

    Not cosmetic. SqueezeNet on Hailo is exported with end_node_names terminating the graph at
    AdaptiveAveragePool, because the trailing flatten has no consumer to fold into and the parser
    rejects it; the flatten therefore happens on the host. The same model on TensorRT does it
    in-graph. Without this carried per model AND per platform, the two platforms' accuracies
    disagree for a reason that is invisible in the results.

    Attributes:
        flatten: Whether the host must flatten trailing spatial dimensions.
        dequantise: Whether the host must apply a scale and zero point.
        scale: Output quantisation scale, when dequantise is True.
        zero_point: Output quantisation zero point, when dequantise is True.
        squeeze_axes: Axes to drop before flattening, e.g. the 1x1 spatial dims left by a pool.
        graph_truncated: Node the export graph was terminated at, empty when the graph is whole.
            Copied from the export ledger and reported with the accuracy number.
    """

    flatten: bool = False
    dequantise: bool = False
    scale: float = 1.0
    zero_point: int = 0
    squeeze_axes: tuple[int, ...] = ()
    graph_truncated: str = ""


# ---------------------------------------------------------------------------------------------
# Resource sampling
# ---------------------------------------------------------------------------------------------


@runtime_checkable
class ResourceSampler(Protocol):
    """A source of power or memory telemetry for one platform.

    Availability differs sharply: the Orin Nano exposes rail power through INA3221 sysfs nodes,
    the Raspberry Pi 5 through its PMIC ADC, the Edge TPU exposes nothing at all. A sampler
    therefore reports whether it can measure before it is asked to, and an unavailable sampler
    states why — so a blank power column in the results distinguishes "the platform cannot" from
    "nobody ran the meter", which a reader otherwise cannot tell.

    Implementations live in bench/telemetry.py.
    """

    name: str

    def available(self) -> tuple[bool, str]:
        """Report whether this sampler can measure on this machine.

        Returns:
            (True, source description) when usable, (False, reason) otherwise.
        """
        ...

    def start(self) -> None:
        """Begin sampling."""
        ...

    def stop(self) -> dict[str, Any]:
        """End sampling and summarise.

        Returns:
            Ledger columns, which must include a field naming the measurement source.
        """
        ...


def peak_rss_bytes() -> int | None:
    """Read this process's peak resident set size.

    VmHWM is the kernel's own high-water mark and needs no sampling thread, so it cannot miss a
    transient peak the way polling can. It covers the host process only: weights resident in an
    accelerator's own memory are not included, and each runner reports those separately where its
    runtime exposes them.

    Returns:
        Peak RSS in bytes, or None where /proc is unavailable.

    Raises:
        None.
    """
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def reset_peak_rss() -> bool:
    """Clear the kernel's peak-RSS high-water mark so the next read covers only what follows.

    Without this the figure reported for inference includes the peak reached while loading the
    model and the validation set, which on the smaller models is the larger of the two.

    Returns:
        True when the mark was reset, False where the kernel does not permit it.

    Raises:
        None.
    """
    try:
        # Writing "5" to clear_refs resets the high-water mark; supported since Linux 4.0 and
        # silently absent on some hardened kernels, hence the permissive failure.
        with open("/proc/self/clear_refs", "w", encoding="utf-8") as handle:
            handle.write("5")
        return True
    except OSError:
        return False


# ---------------------------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------------------------


class Runner(abc.ABC):
    """One model, loaded on one platform, measured one way.

    Subclasses implement four narrow methods — load, preprocess, infer, postprocess — and inherit
    predict(), which fixes the order of the stages, the placement of the synchronisation points
    and the timing. The template is deliberate: a subclass that preprocessed inside infer() would
    report a device latency that includes host work, and the resulting cross-platform comparison
    would be wrong in a direction nobody could detect from the numbers.

    Attributes:
        platform: Platform name, matching the export target directory.
    """

    platform: ClassVar[str] = ""

    def __init__(self, artifact: Path, preprocess: PreprocessSpec,
                 postprocess: PostprocessSpec) -> None:
        """Record what this runner will load.

        Args:
            artifact: Path of the compiled artefact for this platform.
            preprocess: How to turn raw uint8 NHWC into this artefact's input.
            postprocess: What the host must do to this artefact's output.
        """
        self.artifact = Path(artifact)
        self.pre_spec = preprocess
        self.post_spec = postprocess
        self._info: RunnerInfo | None = None

    # -- interface implemented per platform ----------------------------------------------------

    @abc.abstractmethod
    def load(self) -> RunnerInfo:
        """Load the artefact and report what was actually loaded.

        Returns:
            A populated RunnerInfo, including the device the runtime truly selected.

        Raises:
            RunnerError: If the artefact cannot be loaded on this machine.
        """

    @abc.abstractmethod
    def preprocess(self, images: np.ndarray) -> Any:
        """Convert raw uint8 NHWC images into this artefact's input tensor, on the host.

        Args:
            images: uint8 array, NHWC, already decoded but otherwise raw.

        Returns:
            Whatever infer() accepts for this platform.

        Raises:
            RunnerError: If the images do not match the expected geometry.
        """

    @abc.abstractmethod
    def infer(self, prepared: Any) -> Any:
        """Run the device inference and nothing else.

        No host work belongs here: no normalisation, no dequantisation, no argmax. Work placed
        here is charged to the accelerator.

        Args:
            prepared: The output of preprocess().

        Returns:
            The raw device output, undecoded.

        Raises:
            RunnerError: If inference fails.
        """

    @abc.abstractmethod
    def postprocess(self, raw: Any) -> np.ndarray:
        """Convert the raw device output into logits, on the host.

        Args:
            raw: The output of infer().

        Returns:
            float32 array of shape (batch, classes).

        Raises:
            RunnerError: If the output cannot be interpreted.
        """

    def sync(self) -> None:
        """Block until the device has finished all queued work.

        The default is a no-op, which is correct for synchronous runtimes. Asynchronous ones —
        TensorRT in particular — must override it, or the measured inference time will be the
        time to enqueue rather than the time to execute.

        Returns:
            None.

        Raises:
            None.
        """
        return None

    def close(self) -> None:
        """Release the device and any allocations.

        Returns:
            None.

        Raises:
            None.
        """
        return None

    # -- fixed measurement path ----------------------------------------------------------------

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, Timing]:
        """Run one full inference and time its three stages separately.

        The device is drained BEFORE the inference window opens, so that work left over from the
        previous iteration is not billed to this one; that drain is reported as sync_ms rather
        than discarded, because an unexpectedly large value is itself a finding.

        Args:
            images: uint8 array, NHWC.

        Returns:
            A tuple of the logits and the stage timings.

        Raises:
            RunnerError: Propagated from any stage.
        """
        t0 = time.perf_counter_ns()
        prepared = self.preprocess(images)
        t1 = time.perf_counter_ns()

        self.sync()
        t2 = time.perf_counter_ns()

        raw = self.infer(prepared)
        self.sync()
        t3 = time.perf_counter_ns()

        logits = self.postprocess(raw)
        t4 = time.perf_counter_ns()

        return logits, Timing(pre_ms=_ms(t0, t1),
                              sync_ms=_ms(t1, t2),
                              infer_ms=_ms(t2, t3),
                              post_ms=_ms(t3, t4),
                              e2e_ms=_ms(t0, t4))

    # -- helpers -------------------------------------------------------------------------------

    @property
    def info(self) -> RunnerInfo:
        """Return what load() reported.

        Returns:
            The RunnerInfo produced by load().

        Raises:
            RunnerError: If load() has not been called.
        """
        if self._info is None:
            raise RunnerError(f"{type(self).__name__}.load() has not been called")
        return self._info

    def describe_artifact(self) -> dict[str, Any]:
        """Hash and size the artefact about to be measured.

        Tying every latency to the SHA of the binary that produced it is what allows a result to
        be traced back to one export run, rather than to a filename that has since been rebuilt.

        Returns:
            Mapping with artifact, artifact_sha and artifact_bytes.

        Raises:
            RunnerError: If the artefact does not exist.
        """
        if not self.artifact.exists():
            raise RunnerError(f"artefact not found: {self.artifact}")
        digest = hashlib.sha256()
        with open(self.artifact, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return {"artifact": str(self.artifact),
                "artifact_sha": digest.hexdigest()[:16],
                "artifact_bytes": self.artifact.stat().st_size}

    def __enter__(self) -> "Runner":
        """Load the artefact on entry.

        Returns:
            This runner, loaded.

        Raises:
            RunnerError: Propagated from load().
        """
        self._info = self.load()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Release the device on exit.

        Args:
            *exc_info: Standard exception triple, unused.

        Returns:
            None.
        """
        self.close()


class RunnerError(RuntimeError):
    """Raised when a platform runner cannot load or execute an artefact."""


def host_description() -> dict[str, Any]:
    """Describe the machine taking the measurement.

    Recorded once per run. Engines and compiled graphs are tied to their build host, and the
    numbers are tied to the thermal and clock state of the measuring host, so the result is only
    interpretable with the machine named.

    Returns:
        Mapping of host facts: hostname, kernel, architecture, CPU count and, where present, the
        Jetson model string.

    Raises:
        None.
    """
    import platform as _platform

    facts: dict[str, Any] = {
        "host": _platform.node(),
        "kernel": _platform.release(),
        "machine": _platform.machine(),
        "cpu_count": os.cpu_count() or 0,
        "python": _platform.python_version(),
    }
    # Present on Tegra devices and the single most useful line for identifying which board took
    # a measurement; absent elsewhere, hence the quiet skip.
    model = Path("/proc/device-tree/model")
    try:
        if model.exists():
            facts["board"] = model.read_bytes().decode("utf-8", "replace").strip("\x00").strip()
    except OSError:
        pass
    return facts