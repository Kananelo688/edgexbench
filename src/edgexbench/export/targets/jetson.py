"""
FILENAME:       src/edgexbench/export/targets/jetson.py
DESCRIPTION:    Jetson Orin Nano target, producing a TensorRT engine.

                THIS TARGET MUST RUN ON THE JETSON ITSELF. A TensorRT engine is specialised to
                the GPU architecture, the TensorRT version, the CUDA and cuDNN versions and the
                driver of the machine that built it, and the runtime refuses an engine built
                elsewhere. There is no cross-compilation path in the ordinary workflow, so the
                build host is recorded in the sidecar precisely so a mismatched engine is
                identifiable rather than merely baffling.

                The Orin Nano has no deep-learning accelerator — that is on the larger Orin
                modules — so everything runs on the GPU through TensorRT, and no fallback flag
                for it exists here.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-14
"""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any

import numpy as np

from edgexbench.export.base import (ExportContext, ExportError, ExportTarget, ToolchainError,
                                    have_module, module_version)
from edgexbench.export.calibration import to_nchw_float

# Scratch space for the tactic search, not the engine's runtime footprint. Too small and the
# builder silently skips its fastest algorithms; the Orin Nano shares memory with the CPU, so
# this is capped rather than generous.
DEFAULT_WORKSPACE_MB: int = 2048

# Builder messages at or above this severity are kept. INFO is the level at which TensorRT
# reports missing dynamic ranges and the precision it settled on, which is the whole reason the
# log is captured; VERBOSE adds per-tactic timing and runs to tens of megabytes per model.
DEFAULT_TRT_LOG_LEVEL: str = "INFO"

# Resolved once; see _census_module.
_CENSUS_MODULE: Any = None


def _census_module() -> Any:
    """Load the precision-census parser from tools/engine_census.py.

    The parser lives in the standalone tool rather than here so that there is exactly one
    definition of the metric in the repository: the figure written into the ledger during
    export and the figure produced by running the tool over the same engine afterwards cannot
    disagree, because they are the same code. The tool is kept free of edgexbench imports so a
    reviewer can point it at an engine file without installing the pipeline, which is why the
    dependency runs in this direction and not the other.

    Args:
        None.

    Returns:
        The imported engine_census module.

    Raises:
        ImportError: If the tool cannot be located or loaded. Callers treat this as a failed
            census, never as a failed build.
    """
    global _CENSUS_MODULE
    if _CENSUS_MODULE is not None:
        return _CENSUS_MODULE

    import importlib.util

    # src/edgexbench/export/targets/jetson.py -> four levels up is the repository root.
    tool = Path(__file__).resolve().parents[4] / "tools" / "engine_census.py"
    if not tool.exists():
        raise ImportError(f"tools/engine_census.py not found at {tool}")

    spec = importlib.util.spec_from_file_location("edgexbench_engine_census", tool)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {tool}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _CENSUS_MODULE = module
    return module


def _make_trt_logger(trt, log_path: Path, capture_level: str):
    """Create a TensorRT logger that writes every builder message to a file.

    TensorRT reports its reasons — a tensor with no dynamic range, a layer with no INT8
    implementation, a precision it declined to honour — through the logger and nowhere else.
    The default logger discards them to the console, so a completed sweep leaves no record of
    why any engine came out the way it did, and the question can then only be answered by
    rebuilding. The file is the evidence; without it the ledger states an outcome with no
    account of its cause.

    Args:
        trt: The imported tensorrt module.
        log_path: File to append builder messages to.
        capture_level: Minimum severity kept, one of INTERNAL_ERROR, ERROR, WARNING, INFO,
            VERBOSE.

    Returns:
        A logger instance with a close() method, usable anywhere trt.Logger is.

    Raises:
        ValueError: If capture_level is not a recognised severity name.
    """
    severities = {name: getattr(trt.ILogger.Severity, name)
                  for name in ("INTERNAL_ERROR", "ERROR", "WARNING", "INFO", "VERBOSE")}
    if capture_level.upper() not in severities:
        raise ValueError(f"unknown TensorRT log level {capture_level!r}; "
                         f"expected one of {sorted(severities)}")
    threshold = int(severities[capture_level.upper()])
    console = int(severities["WARNING"])

    class _FileLogger(trt.ILogger):
        """Tees builder messages to a file, echoing warnings and errors to the console."""

        def __init__(self) -> None:
            """Open the log file for appending."""
            trt.ILogger.__init__(self)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(log_path, "a", encoding="utf-8", errors="replace")

        def log(self, severity, msg) -> None:
            """Record one builder message.

            Args:
                severity: TensorRT severity enum for this message.
                msg: The message text.

            Returns:
                None.
            """
            # SAFETY: a logger that raises aborts the build it was meant to document. Any
            # failure here is swallowed deliberately.
            try:
                level = int(severity)
                if level <= threshold:
                    self._handle.write(f"[{severity.name}] {msg}\n")
                    self._handle.flush()
                if level <= console:
                    print(f"      [TRT {severity.name}] {msg}", flush=True)
            except Exception:
                pass

        def close(self) -> None:
            """Close the log file.

            Returns:
                None.
            """
            try:
                self._handle.close()
            except Exception:
                pass

    return _FileLogger()


def _make_calibrator(trt, images: np.ndarray, cache_path: Path):
    """Build an INT8 calibrator that feeds the frozen calibration images.

    TensorRT drives calibration itself: it repeatedly requests a batch, runs the network and
    records activation histograms. The only responsibility here is handing it correctly
    preprocessed data in device memory.

    Entropy calibration is the vendor's recommended default for convolutional networks. It is
    algorithmically different from what the Edge TPU and Hailo toolchains do, and that
    difference is deliberate: the common track fixes the calibration DATA and lets each vendor
    apply its own default algorithm, because forcing a shared algorithm across these toolchains
    is not possible.

    NOTE: IInt8EntropyCalibrator2 is deprecated as of TensorRT 10.1 and removed in 11.x.
    Reproducing this work on a newer stack requires explicit Q/DQ quantisation instead.

    Args:
        trt: The imported tensorrt module.
        images: uint8 NHWC calibration images.
        cache_path: Where to read and write the calibration cache.

    Returns:
        A calibrator instance.
    """
    import pycuda.driver as cuda

    class _EntropyCalibrator(trt.IInt8EntropyCalibrator2):
        """Feeds preprocessed calibration batches to the TensorRT builder."""

        def __init__(self) -> None:
            """Allocate the device buffer and prepare the calibration data."""
            super().__init__()
            self._data = to_nchw_float(images)
            self._batch = 1               # engines here are built at a static batch of 1
            self._index = 0
            self._cache = cache_path
            # One reusable device buffer. Allocating per batch would waste time and can
            # fragment the Orin's shared memory.
            self._device_input = cuda.mem_alloc(self._data[0:1].nbytes)

        def get_batch_size(self) -> int:
            """Report the calibration batch size.

            Returns:
                The batch size.
            """
            return self._batch

        def get_batch(self, names):
            """Copy the next batch to the device and return its pointer.

            Args:
                names: Input tensor names requested by the builder.

            Returns:
                A single-element list holding the device pointer, or None when exhausted.
            """
            if self._index >= len(self._data):
                return None               # None tells the builder calibration is complete
            chunk = np.ascontiguousarray(self._data[self._index:self._index + self._batch])
            cuda.memcpy_htod(self._device_input, chunk)
            self._index += self._batch
            return [int(self._device_input)]

        def read_calibration_cache(self):
            """Return a previously written calibration cache, if present.

            Reusing the cache skips the calibration passes entirely, which makes a rebuild much
            faster and guarantees identical scales are reused.

            Returns:
                The cache bytes, or None.
            """
            return self._cache.read_bytes() if self._cache.exists() else None

        def write_calibration_cache(self, cache) -> None:
            """Persist the calibration cache.

            Args:
                cache: Cache bytes from the builder.

            Returns:
                None.
            """
            self._cache.write_bytes(cache)

    return _EntropyCalibrator()


class JetsonTarget(ExportTarget):
    """Jetson Orin Nano, via TensorRT."""

    name = "jetson"
    artifact_suffix = ".engine"        # replaced per run; precision is encoded in the name
    needs_calibration = True
    description = "Jetson Orin Nano — TensorRT engine (must be built on the device)"

    def __init__(self, precision: str = "int8") -> None:
        """Initialise the target for one precision.

        Args:
            precision: One of "int8", "fp16" or "fp32".
        """
        self.precision = precision
        # Encoding the precision in the filename lets the three variants coexist, and makes the
        # skip rule treat them independently.
        self.artifact_suffix = f"_{precision}.engine"
        self.needs_calibration = precision == "int8"

    def check_toolchain(self) -> dict[str, Any]:
        """Verify TensorRT, and PyCUDA when calibrating, are importable.

        Returns:
            Mapping describing the detected toolchain.

        Raises:
            ToolchainError: If TensorRT or PyCUDA is unavailable.
        """
        if not have_module("tensorrt"):
            raise ToolchainError(
                "tensorrt is not importable. This target must run ON THE JETSON, where "
                "TensorRT ships with JetPack. Engines are not portable between machines, so "
                "building one on another host would be pointless even if TensorRT were present.")
        if self.precision == "int8" and not have_module("pycuda"):
            raise ToolchainError(
                "pycuda is required to feed the INT8 calibrator: pip install pycuda")
        info = {"tensorrt": module_version("tensorrt"), "machine": platform.machine(),
                "precision": self.precision}
        if platform.machine() != "aarch64":
            print(f"\n  WARNING: this machine is {platform.machine()}, not aarch64. If this is "
                  f"not the Jetson, the engines produced here will NOT load on it.\n")
            info["host_mismatch"] = True
        return info

    def host_note(self) -> str:
        """Describe where this target may be built.

        Returns:
            A note on the host requirement and the clock settings for benchmarking.
        """
        return ("Run this ON the Jetson. Engines are tied to the GPU architecture, the "
                "TensorRT and CUDA versions and the driver, and will not load elsewhere.\n"
                "    Before benchmarking, fix the power mode and clocks or the numbers are not "
                "reproducible:\n"
                "      sudo nvpmodel -m 0 && sudo jetson_clocks")

    def _allow_fp16(self, ctx: ExportContext) -> bool:
        """Decide whether FP16 accompanies INT8 in the builder flags.

        Enabling FP16 alongside INT8 gives the builder a fallback for layers it will not run in
        INT8. It also makes the two causes of a low INT8 share indistinguishable: a layer may be
        FP16 because no dynamic range was available for it, or because TensorRT measured FP16
        faster. Building the same model with INT8 alone separates them — missing ranges then
        fall to FP32, while a timing preference cannot be expressed at all.

        NOTE: the environment variable is a deliberate escape hatch so this experiment can be
        run without also editing the CLI in exporter.py. The option is the supported route once
        the flag is plumbed through.

        Args:
            ctx: Export context.

        Returns:
            True when FP16 should be enabled alongside INT8.

        Raises:
            None.
        """
        if ctx.option("no_fp16"):
            return False
        return os.environ.get("EDGEXBENCH_NO_FP16", "") not in ("1", "true", "TRUE", "yes")

    def _census(self, engine_path: Path) -> dict[str, Any]:
        """Measure what precision the builder actually chose, by re-reading the written engine.

        Enabling the INT8 builder flag is permission, not instruction: TensorRT selects a
        higher-precision kernel wherever that is faster or where no INT8 implementation exists.
        An engine labelled int8 may therefore contain little or no INT8 arithmetic, and nothing
        in the build log says so. This is the Jetson counterpart of the Edge TPU's mapped-
        operation fraction — how much of the requested treatment the model actually received —
        and without it a latency comparison across platforms rests on an assumption.

        The engine on disk is re-read rather than the in-memory one inspected, so that this
        measurement is byte-for-byte the one tools/engine_census.py produces later.

        NOTE: counts are over post-fusion ENGINE layers, not ONNX nodes, so they are not
        numerically comparable with the Edge TPU's operation counts. They answer the same
        question in different units.

        Args:
            engine_path: Path of the engine just written.

        Returns:
            The census columns, or a single census_error field when the parser is unavailable.

        Raises:
            None.
        """
        try:
            return _census_module().census_engine(engine_path)
        except Exception as exc:
            return {"census_error": f"{type(exc).__name__}: {exc}"[:300]}

    def _simplify(self, ctx: ExportContext) -> Path:
        """Simplify the ONNX graph before converting, when the simplifier is available.

        Args:
            ctx: Export context.
        Returns:
            Path of the simplified ONNX graph, or the original if simplification is unavailable.
        """
        # Recorded, and announced when skipped. Whether a graph was simplified changes what the
        # parser sees, so an environment lacking onnxsim would silently produce artefacts that
        # are not comparable with the rest - the same reporting the Edge TPU target does, so the
        # two platforms' ledgers can be read against each other.
        if ctx.option("no_simplify"):
            ctx.measure(onnx_simplified=False, simplify_skipped="disabled by --no-simplify")
            return ctx.onnx_path

        if not have_module("onnxsim"):
            print("      onnxsim is not installed; parsing the ORIGINAL graph. Artefacts from "
                  "this run are not comparable with simplified ones (pip install onnxsim)")
            ctx.measure(onnx_simplified=False, simplify_skipped="onnxsim not installed")
            return ctx.onnx_path

        try:
            import onnx
            from onnxsim import simplify

            model, ok = simplify(onnx.load(str(ctx.onnx_path)))
            if not ok:
                print("      onnxsim could not verify the simplified graph; using the original")
                ctx.measure(onnx_simplified=False, simplify_skipped="onnxsim check failed")
                return ctx.onnx_path
            out = ctx.work_path(f"{ctx.model}_simplified.onnx")
            onnx.save(model, str(out))
            ctx.measure(onnx_simplified=True)
            return out
        except Exception as exc:
            print(f"      onnxsim skipped ({type(exc).__name__}); parsing the original graph")
            ctx.measure(onnx_simplified=False,
                        simplify_skipped=f"{type(exc).__name__}: {exc}"[:200])
            return ctx.onnx_path

    def export(self, ctx: ExportContext) -> dict[str, Any]:
        """Build a TensorRT engine for one model.

        Args:
            ctx: Export context.

        Returns:
            Extra columns for the results row, including the engine's input and output shapes.

        Raises:
            ExportError: If parsing or building fails.
        """
        import tensorrt as trt

        if self.precision == "int8":
            # Creating the CUDA context before any device allocation the calibrator makes.
            import pycuda.autoinit  # noqa: F401

        out_path = ctx.out_dir / f"{ctx.model}{self.artifact_suffix}"
        log_path = ctx.out_dir / "logs" / f"{ctx.model}_{self.precision}.log"
        log_level = str(ctx.option("trt_log_level", DEFAULT_TRT_LOG_LEVEL))

        logger = _make_trt_logger(trt, log_path, log_level)
        try:
            row = self._build(ctx, trt, logger, out_path, log_path, log_level)
        finally:
            # SAFETY: the log must be flushed and closed even when the build raises, because a
            # failed build is exactly the case whose log is worth reading.
            logger.close()
        return row

    def _build(self, ctx: ExportContext, trt, logger, out_path: Path, log_path: Path,
               log_level: str) -> dict[str, Any]:
        """Parse, configure, build and inspect one engine.

        Separated from export() only so the logger can be closed in a finally block without
        wrapping the whole body in an indent.

        Args:
            ctx: Export context.
            trt: The imported tensorrt module.
            logger: The capturing logger, used for the builder, parser and runtime alike so
                that parse errors land in the same file as build messages.
            out_path: Where the serialised engine is written.
            log_path: Where builder messages are being captured.
            log_level: Severity threshold in force, recorded in the row.

        Returns:
            Extra columns for the results row.

        Raises:
            ExportError: If parsing or building fails.
        """
        builder = trt.Builder(logger)

        # An explicit batch dimension is required for graphs sourced from ONNX; the implicit
        # path is legacy and does not accept them.
        flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)

        network = builder.create_network(flag)

        parser = trt.OnnxParser(network, logger)

        onnx_path = self._simplify(ctx)
        print(f"      parsing ONNX graph {onnx_path}...", flush=True)
        if not parser.parse(onnx_path.read_bytes()):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise ExportError(f"[parse] TensorRT rejected the graph: {errors[:500]}")

        print("      configuring builder parameters for TensorRT...", flush=True)
        config = builder.create_builder_config()

        workspace = int(ctx.option("workspace_mb", DEFAULT_WORKSPACE_MB))

        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace * (1 << 20))
        # Must be set BEFORE the build, not after: the engine inspector can only report detail
        # the engine was built to carry. Without this the per-layer precision census below
        # returns layer names alone, and recovering it later means rebuilding every engine.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

        row: dict[str, Any] = {"precision": self.precision,
                               "tensorrt": trt.__version__,
                               "n_layers": network.num_layers,
                               "workspace_mb": workspace,
                               "trt_log": str(log_path.name),
                               "trt_log_level": log_level}

        cache_path = out_path.with_suffix(".cache")

        if self.precision == "int8":
            if not builder.platform_has_fast_int8:
                raise ExportError("this platform reports no fast INT8 support")
            config.set_flag(trt.BuilderFlag.INT8)

            allow_fp16 = self._allow_fp16(ctx)
            if allow_fp16:
                # FP16 alongside INT8 gives the builder a sensible fallback for layers it will
                # not run in INT8, rather than dropping them to FP32.
                config.set_flag(trt.BuilderFlag.FP16)
            else:
                print("      FP16 fallback DISABLED; layers without a usable INT8 range will "
                      "fall to FP32", flush=True)

            if ctx.calibration is None:
                raise ExportError("INT8 requires a calibration set")

            config.int8_calibrator = _make_calibrator(trt, ctx.calibration, cache_path)

            row["calib_n"] = int(len(ctx.calibration))
            # The engine labelled "int8" may be built with two precisions enabled. Recording the
            # flags rather than only the label keeps the artefact honest about what was asked
            # for, separately from the census below which records what was granted.
            row["builder_flags"] = "INT8+FP16" if allow_fp16 else "INT8"

        elif self.precision == "fp16":
            if not builder.platform_has_fast_fp16:
                raise ExportError("this platform reports no fast FP16 support")
            config.set_flag(trt.BuilderFlag.FP16)
            row["builder_flags"] = "FP16"

        else:
            row["builder_flags"] = "FP32"

        print(f"      building TensorRT engine {out_path}... This might take few minutes",
              flush=True)
        serialised = builder.build_serialized_network(network, config)
        if serialised is None:
            raise ExportError(f"[build] TensorRT returned no engine; see {log_path}")
        out_path.write_bytes(serialised)

        # Deserialise once to read back what was actually built. Confirming the shapes catches
        # a wrong resolution before it costs a whole benchmark run.
        print(f"      deserialising TensorRT engine {out_path} to inspect its I/O...", flush=True)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialised)
        row["io"] = [
            {"name": (n := engine.get_tensor_name(i)),
             "shape": list(engine.get_tensor_shape(n)),
             "dtype": str(engine.get_tensor_dtype(n)),
             "mode": str(engine.get_tensor_mode(n))}
            for i in range(engine.num_io_tensors)]

        # What the builder actually chose, as distinct from what was permitted above.
        census = self._census(out_path)
        row.update(census)
        ctx.measure(**census)
        if cache_path.exists():
            row["calibration_cache"] = cache_path.name
            row["calibration_cache_bytes"] = cache_path.stat().st_size

        row["portability"] = "NOT PORTABLE: valid only for this GPU architecture"
        if self.precision == "int8":
            # Unlike the Edge TPU and Hailo, which are integer-only, TensorRT chooses per layer.
            # Stating this is necessary when the numbers are compared across platforms.
            row["precision_note"] = ("TensorRT INT8 is mixed precision: the builder keeps some "
                                     "layers in FP16 or FP32 where that is faster or where "
                                     "INT8 is unsupported for them. See int8_layer_frac for "
                                     "the share it actually chose on this model.")
            frac = census.get("int8_layer_frac")
            # Loud, because an engine built with the INT8 flag can contain almost no INT8 and
            # nothing else in the build reports it. A latency read as "INT8 performance" when
            # the engine is mostly FP16 would be wrong in a way no later analysis recovers.
            if isinstance(frac, (int, float)) and frac < 0.5:
                row["warning"] = (f"only {frac:.0%} of engine layers were built in INT8; this "
                                  f"engine's latency is not an INT8 measurement. Builder "
                                  f"messages are in {log_path.name}")
            elif not isinstance(frac, (int, float)):
                # An unmeasured census is a gap in the record, not a passing grade.
                row["warning"] = (f"precision census unavailable: "
                                  f"{census.get('census_error') or 'no value'}")
        return row