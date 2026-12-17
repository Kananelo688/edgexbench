"""
FILENAME:       src/edgexbench/export/targets/cpu.py
DESCRIPTION:    Raspberry Pi 5 CPU target. Produces a statically quantised INT8 ONNX graph plus
                an unquantised reference copy.
                The Pi has no accelerator, so there is no device-specific binary to emit. This
                target is the control condition of the study: the one platform where every
                architecture is guaranteed to run, against which accelerator speed-ups and
                compile failures are measured.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-14
"""

from __future__ import annotations

import shutil
from typing import Any

import numpy as np

from edgexbench.export.base import (ExportContext, ExportError, ExportTarget, ToolchainError,
                                    have_module, module_version)
from edgexbench.export.calibration import to_nchw_float


class _NpyCalibrationReader:
    """Feeds the frozen calibration images to the ONNX Runtime quantiser.

    The runtime requests one input dictionary per call and stops when None is returned.
    """

    def __init__(self, images: np.ndarray, input_name: str) -> None:
        """Initialise the reader.

        Args:
            images: uint8 NHWC calibration images.
            input_name: Name of the graph's input tensor.
        """
        # Normalisation must match training. Feeding raw pixel values would compute activation
        # ranges for a distribution the model never sees, and the derived scales would be wrong.
        self._data = to_nchw_float(images)
        self._name = input_name
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next calibration input.

        Returns:
            One input dictionary, or None when the set is exhausted.
        """
        if self._index >= len(self._data):
            return None
        batch = self._data[self._index:self._index + 1]
        self._index += 1
        return {self._name: batch}

    def rewind(self) -> None:
        """Reset the reader to the start of the set.

        Returns:
            None.
        """
        self._index = 0


class CpuTarget(ExportTarget):
    """ONNX Runtime INT8 for the Raspberry Pi 5 CPU."""

    name = "rpi-cpu"
    artifact_suffix = "_int8.onnx"
    needs_calibration = True
    description = "Raspberry Pi 5 CPU — statically quantised INT8 ONNX (QDQ)"

    def check_toolchain(self) -> dict[str, Any]:
        """Verify ONNX Runtime and ONNX are installed.

        Returns:
            Mapping describing the detected toolchain.

        Raises:
            ToolchainError: If either package is missing.
        """
        if not have_module("onnxruntime"):
            raise ToolchainError("onnxruntime is not installed: pip install onnxruntime")
        if not have_module("onnx"):
            raise ToolchainError("onnx is not installed: pip install onnx")
        return {"onnxruntime": module_version("onnxruntime"), "onnx": module_version("onnx")}

    def host_note(self) -> str:
        """Describe where this target may be built.

        Returns:
            A note explaining that the output is portable.
        """
        return ("Portable output: a quantised ONNX graph, not machine code. Build anywhere and "
                "copy to the Pi. Graph optimisation is deliberately left to ONNX Runtime at "
                "load time on the Pi, because its fusions are target-specific and optimising "
                "on an x86 host would bake in the wrong decisions.")
    
    def _simplify(self, ctx: ExportContext) -> Path:
            """Simplify the ONNX graph before converting, when the simplifier is available.
    
            Args:
                ctx: Export context.
            Returns:
                Path of the simplified ONNX graph, or the original if simplification is unavailable.
            """
            if ctx.option("no_simplify") or not have_module("onnxsim"):
                        return ctx.onnx_path
            try:
                import onnx
                from onnxsim import simplify
    
                model, ok = simplify(onnx.load(str(ctx.onnx_path)))
                if not ok:
                    return ctx.onnx_path
                out = ctx.work_path(f"{ctx.model}_simplified.onnx")
                onnx.save(model, str(out))
                return out
            except Exception as exc:
                print(f"      onnxsim skipped ({type(exc).__name__}); parsing the original graph")
                return ctx.onnx_path

    def export(self, ctx: ExportContext) -> dict[str, Any]:
        """Quantise one graph to static INT8 and copy the FP32 reference beside it.

        Args:
            ctx: Export context.

        Returns:
            Extra columns for the results row.

        Raises:
            ExportError: If quantisation fails or no calibration set was supplied.
        """
        import onnx
        import onnxruntime as ort
        from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                              quantize_static)
        from onnxruntime.quantization.shape_inference import quant_pre_process

        if ctx.calibration is None:
            raise ExportError("this target quantises and requires a calibration set")

        out_path = ctx.out_dir / f"{ctx.model}{self.artifact_suffix}"

        onnx_path = self._simplify(ctx)
        # The reference is a byte-for-byte copy, so it remains the graph whose parity against
        # the source weights was already verified in the ONNX stage.
        fp32_path = ctx.out_dir / f"{ctx.model}_fp32.onnx"
        shutil.copy2(onnx_path, fp32_path)

        # Shape inference and constant folding before quantisation. Without it, quantize_static
        # frequently fails outright or silently leaves large parts of the graph in float,
        # because it cannot infer the shapes needed to place the quantisation nodes.
        prepared = ctx.work_path(f"{ctx.model}.prepared.onnx")
        try:
            quant_pre_process(str(onnx_path), str(prepared), skip_symbolic_shape=False)
        except Exception as exc:
            raise ExportError(f"shape inference failed: {exc}") from exc

        session = ort.InferenceSession(str(prepared), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        del session

        try:
            quantize_static(
                model_input=str(prepared),
                model_output=str(out_path),
                calibration_data_reader=_NpyCalibrationReader(ctx.calibration, input_name),
                # QDQ is the portable representation: it keeps the graph readable, survives
                # runtime version changes, and is what the ARM INT8 kernels expect.
                quant_format=QuantFormat.QDQ,
                # Unsigned activations with signed weights is the pairing the ARM and XNNPACK
                # integer kernels are written for; the combination is not arbitrary.
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                # Per-channel weight scales. Depthwise convolutions have very different ranges
                # per channel, so a single per-tensor scale destroys accuracy on exactly the
                # mobile architectures this study is about.
                per_channel=True,
                # MinMax is the most conservative and most comparable choice. Entropy and
                # percentile calibration exist, but each vendor's default differs regardless;
                # the common track fixes the data and reports the algorithmic differences.
                calibrate_method=CalibrationMethod.MinMax,
            )
        except Exception as exc:
            raise ExportError(f"static quantisation failed: {exc}") from exc

        graph = onnx.load(str(out_path))
        ops: dict[str, int] = {}
        for node in graph.graph.node:
            ops[node.op_type] = ops.get(node.op_type, 0) + 1
        qdq = ops.get("QuantizeLinear", 0) + ops.get("DequantizeLinear", 0)

        row: dict[str, Any] = {
            "precision": "int8-qdq",
            "calib_n": int(len(ctx.calibration)),
            "n_nodes": len(graph.graph.node),
            "n_qdq_nodes": qdq,
            "fp32_mb": round(fp32_path.stat().st_size / 2 ** 20, 3),
            "quant_format": "QDQ",
            "per_channel": True,
            "calibrate_method": "MinMax",
            "onnxruntime": module_version("onnxruntime"),
        }

        # A graph with almost no quantisation nodes is INT8 in name only, and its latency will
        # look suspiciously like FP32. Better caught here than puzzled over in the results.
        if qdq < 4:
            row["warning"] = (f"only {qdq} quantisation nodes were inserted; this graph is "
                              f"largely unquantised and its timings are not an INT8 result")
        return row