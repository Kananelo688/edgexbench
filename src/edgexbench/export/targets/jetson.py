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


def engine_precision_census(engine, trt) -> dict[str, Any]:
    """Count the precision the builder actually chose for each layer of a built engine.

    Enabling the INT8 builder flag is permission, not instruction: TensorRT selects a
    higher-precision kernel wherever that is faster or where no INT8 implementation exists. An
    engine labelled int8 may therefore contain little or no INT8 arithmetic, and nothing in the
    build log says so. This is the Jetson counterpart of the Edge TPU's mapped-operation
    fraction - how much of the requested treatment the model actually received - and without it
    a latency comparison across platforms rests on an assumption rather than a measurement.

    NOTE: the counts are over post-fusion ENGINE layers, not ONNX nodes, so they are not
    numerically comparable with the Edge TPU's operation counts. They answer the same question
    in different units.

    Args:
        engine: A deserialised ICudaEngine, built with DETAILED profiling verbosity.
        trt: The imported tensorrt module.

    Returns:
        Mapping with the layer count, the per-precision histogram and the INT8 share, or a
        single error field when the inspector output cannot be read.
    """
    import json
    from collections import Counter

    try:
        inspector = engine.create_engine_inspector()
        info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    except Exception as exc:
        return {"precision_census_error": f"{type(exc).__name__}: {exc}"[:200]}

    layers = info.get("Layers", info) if isinstance(info, dict) else info
    if not isinstance(layers, list):
        return {"precision_census_error": f"unexpected inspector payload: {type(layers).__name__}"}

    counts: Counter = Counter()
    for layer in layers:
        if not isinstance(layer, dict):
            # With LAYER_NAMES_ONLY verbosity each entry is a bare string. Counting these as
            # unknown rather than failing makes the omission visible in the ledger.
            counts["UNKNOWN"] += 1
            continue
        # NVIDIA state that new keys may be added to this payload in future releases, and the
        # spelling has already varied, so several are tried before a layer is given up on.
        value = (layer.get("Precision") or layer.get("ComputePrecision")
                 or layer.get("OutputDataType") or "UNKNOWN")
        counts[str(value).upper()] += 1

    total = sum(counts.values())
    int8 = sum(n for name, n in counts.items() if "INT8" in name)
    return {"engine_layers": total,
            "int8_layers": int8,
            "int8_layer_frac": round(int8 / total, 4) if total else None,
            "precision_mix": "; ".join(f"{k}={v}" for k, v in counts.most_common())}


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
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)

        # An explicit batch dimension is required for graphs sourced from ONNX; the implicit
        # path is legacy and does not accept them.
        flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        
        network = builder.create_network(flag)
        
        parser = trt.OnnxParser(network, logger)
        
        onnx_path = self._simplify(ctx)
        print(f"      parsing ONNX graph {onnx_path}...", flush = True)
        if not parser.parse(onnx_path.read_bytes()):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise ExportError(f"[parse] TensorRT rejected the graph: {errors[:500]}")

        print(f"      configuring builder parameters for TensorRT...", flush = True)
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
                               "workspace_mb": workspace}
        
        cache_path = out_path.with_suffix(".cache")

        if self.precision == "int8":
            if not builder.platform_has_fast_int8:
                raise ExportError("this platform reports no fast INT8 support")
            config.set_flag(trt.BuilderFlag.INT8)
            # FP16 is enabled alongside INT8 deliberately: it gives the builder a sensible
            # fallback for layers it will not run in INT8, rather than dropping them to FP32.
            config.set_flag(trt.BuilderFlag.FP16)
            if ctx.calibration is None:
                raise ExportError("INT8 requires a calibration set")
            
            config.int8_calibrator = _make_calibrator(trt, ctx.calibration, cache_path)
            
            row["calib_n"] = int(len(ctx.calibration))
            # The engine labelled "int8" is built with two precisions enabled. Recording the
            # flags rather than only the label keeps the artefact honest about what was asked
            # for, separately from the census below which records what was granted.
            row["builder_flags"] = "INT8+FP16"
        
        elif self.precision == "fp16":
            if not builder.platform_has_fast_fp16:
                raise ExportError("this platform reports no fast FP16 support")
            config.set_flag(trt.BuilderFlag.FP16)
            row["builder_flags"] = "FP16"
        
        
        else:
            row["builder_flags"] = "FP32"

        print(f"      building TensorRT engine {out_path}... This might take few minutes", flush = True)
        serialised = builder.build_serialized_network(network, config)
        if serialised is None:
            raise ExportError("[build] TensorRT returned no engine; rerun with a verbose logger")
        out_path.write_bytes(serialised)

        # Deserialise once to read back what was actually built. Confirming the shapes catches
        # a wrong resolution before it costs a whole benchmark run.
        print(f"      deserialising TensorRT engine {out_path} to inspect its I/O...", flush = True)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialised)
        row["io"] = [
            {"name": (n := engine.get_tensor_name(i)),
             "shape": list(engine.get_tensor_shape(n)),
             "dtype": str(engine.get_tensor_dtype(n)),
             "mode": str(engine.get_tensor_mode(n))}
            for i in range(engine.num_io_tensors)]

        # What the builder actually chose, as distinct from what was permitted above.
        census = engine_precision_census(engine, trt)
        row.update(census)
        ctx.measure(**census)
        if cache_path.exists():
            row["calibration_cache"] = cache_path.name

        row["portability"] = ("NOT PORTABLE: valid only for this GPU architecture")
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
            if frac is not None and frac < 0.5:
                row["warning"] = (f"only {frac:.0%} of engine layers were built in INT8; this "
                                  f"engine's latency is not an INT8 measurement")
        return row