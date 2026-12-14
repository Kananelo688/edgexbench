"""
FILENAME:       src/edgexbench/export/targets/tpu.py
DESCRIPTION:    Coral Edge TPU target. Carries a graph across three frameworks:
                ONNX -> TensorFlow SavedModel -> full-integer TFLite -> Edge TPU binary.
                The chain is long because the Edge TPU compiler accepts exactly one input
                format and there is no ONNX path to it. The riskiest hop is ONNX to TensorFlow:
                ONNX is channels-first, TFLite is channels-last, and where the converter cannot
                rewrite a layout cleanly it inserts transposes, which are a common reason an
                otherwise-supported model is pushed back to the host.
                The compiler transcript is parsed rather than discarded: the split between
                operations it accepted and operations it refused is the deployability result
                this target exists to produce.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-14
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from edgexbench.export.base import (ExportContext, ExportError, ExportTarget, ToolchainError,
                                    have_command, have_module, module_version, run_logged)
from edgexbench.export.calibration import to_nhwc_float


def parse_compiler_log(text: str) -> dict[str, Any]:
    """Extract the operation mapping from an Edge TPU compiler transcript.

    Written defensively with regular expressions because the exact wording has changed between
    compiler releases. A line that does not match leaves its field unset rather than aborting a
    sweep of a dozen models.

    Args:
        text: Full compiler transcript.

    Returns:
        Mapping with the operation counts, the accelerator fraction, the compiler version and
        any reported reason for refusing an operation.
    """
    out: dict[str, Any] = {}

    def grab(pattern: str, cast=int):
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            return None
        try:
            return cast(match.group(1).replace(",", ""))
        except (TypeError, ValueError):
            return None

    out["ops_tpu"] = grab(r"operations that will run on Edge TPU:\s*([\d,]+)")
    out["ops_cpu"] = grab(r"operations that will run on CPU:\s*([\d,]+)")
    out["compiler_version"] = (match.group(1) if (match := re.search(
        r"Edge TPU Compiler version\s*(\S+)", text)) else None)
    out["on_chip_mb"] = grab(
        r"On-chip memory used for caching model parameters:\s*([\d.]+)\s*MiB", cast=float)
    out["off_chip_mb"] = grab(
        r"Off-chip memory used for streaming uncached model parameters:\s*([\d.]+)\s*MiB",
        cast=float)

    if out["ops_tpu"] is not None and out["ops_cpu"] is not None:
        total = out["ops_tpu"] + out["ops_cpu"]
        out["ops_total"] = total
        # The headline deployability number: the share of the graph the accelerator accepted.
        out["tpu_frac"] = round(out["ops_tpu"] / total, 4) if total else 0.0

    reasons = re.findall(
        r"Operation (?:is (?:working on an unsupported data type|otherwise supported, but not "
        r"mapped due to some unspecified limitation)|not supported)[^\n]*", text)
    out["unsupported_notes"] = "; ".join(dict.fromkeys(reasons))[:500] or None
    return out


class TpuTarget(ExportTarget):
    """Coral Edge TPU, via onnx2tf and the Edge TPU compiler."""

    name = "tpu"
    artifact_suffix = "_edgetpu.tflite"
    needs_calibration = True
    description = "Coral Edge TPU — onnx2tf, full-integer TFLite, edgetpu_compiler"

    def check_toolchain(self) -> dict[str, Any]:
        """Verify the three-stage toolchain is present.

        Returns:
            Mapping describing the detected toolchain.

        Raises:
            ToolchainError: If any stage is missing.
        """
        missing = []
        if not have_command("onnx2tf"):
            missing.append("onnx2tf (pip install onnx2tf)")
        if not have_module("tensorflow"):
            missing.append("tensorflow (pip install 'tensorflow<=2.19.0')")
        if not have_command("edgetpu_compiler"):
            missing.append("edgetpu_compiler (apt install edgetpu-compiler; x86_64 Linux only)")
        if missing:
            raise ToolchainError(
                "Edge TPU toolchain incomplete:\n  - " + "\n  - ".join(missing) +
                "\n\nSee the target's host note for the full environment recipe.")
        return {"tensorflow": module_version("tensorflow"),
                "onnx2tf": module_version("onnx2tf"),
                "edgetpu_compiler": shutil.which("edgetpu_compiler")}

    def host_note(self) -> str:
        """Describe where this target may be built.

        Returns:
            A note on the host requirement.
        """
        return ("x86_64 Linux only: edgetpu_compiler has no ARM build, so this cannot run on "
                "the Raspberry Pi that hosts the accelerator. Build here, copy the .tflite over.")

    def _to_saved_model(self, ctx: ExportContext) -> Path:
        """Convert the ONNX graph to a TensorFlow SavedModel.

        onnx2tf is used rather than the older converter because it rewrites the layout properly
        instead of wrapping every convolution in a transpose pair, which is the difference
        between a model the accelerator accepts and one it refuses.

        Args:
            ctx: Export context.

        Returns:
            Path of the generated SavedModel directory.

        Raises:
            ExportError: If the conversion fails.
        """
        saved = ctx.work_path(f"{ctx.model}_saved_model")
        if saved.exists():
            shutil.rmtree(saved, ignore_errors=True)

        result = run_logged(
            ["onnx2tf", "-i", str(ctx.onnx_path), "-o", str(saved),
             "-osd",     # emit a SavedModel, not only the converter's own TFLite files
             "-coion",   # keep the original input and output names so later stages match
             "-n"],      # non-verbose
            ctx.log_path("onnx2tf"))
        if not result.ok or not saved.exists():
            raise ExportError(
                f"onnx2tf failed (exit {result.returncode}); see "
                f"{result.log_path.name}. Tail: {result.tail(300)}")
        return saved

    def _to_int8_tflite(self, ctx: ExportContext, saved: Path, out: Path) -> dict[str, Any]:
        """Convert a SavedModel to a fully integer-quantised TFLite model.

        Args:
            ctx: Export context.
            saved: SavedModel directory.
            out: Destination TFLite path.

        Returns:
            Mapping describing the converted model.

        Raises:
            ExportError: If conversion fails.
        """
        import tensorflow as tf

        # Channels-last here, not channels-first: TensorFlow's layout. Normalisation must match
        # training, or the computed activation ranges describe a distribution never seen.
        calib = to_nhwc_float(ctx.calibration)

        def representative_dataset():
            """Yield one calibration sample at a time for the converter.

            Yields:
                A single-element list holding one input batch.
            """
            for i in range(len(calib)):
                yield [calib[i:i + 1]]

        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        # Full integer, enforced. Without this restriction the converter silently falls back to
        # float for operations it cannot quantise, producing a hybrid model the Edge TPU
        # compiler refuses outright.
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        # Integer input and output. The accelerator accepts float I/O and converts on the host,
        # but that adds a conversion to every inference and would contaminate the latency
        # measurement this pipeline feeds.
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

        try:
            out.write_bytes(converter.convert())
        except Exception as exc:
            raise ExportError(f"TFLite INT8 conversion failed: {exc}") from exc

        interpreter = tf.lite.Interpreter(model_path=str(out))
        interpreter.allocate_tensors()
        details = interpreter.get_tensor_details()
        n_float = sum(1 for d in details if d["dtype"] in (np.float32, np.float16))
        return {"tflite_tensors": len(details),
                "tflite_int8_tensors": sum(1 for d in details if d["dtype"] == np.int8),
                "tflite_float_tensors": n_float,
                "tflite_input_dtype": interpreter.get_input_details()[0]["dtype"].__name__,
                "tensorflow": tf.__version__}

    def export(self, ctx: ExportContext) -> dict[str, Any]:
        """Run the full Edge TPU chain for one model.

        Args:
            ctx: Export context.

        Returns:
            Extra columns for the results row, including the operation mapping.

        Raises:
            ExportError: If any stage fails.
        """
        if ctx.calibration is None:
            raise ExportError("this target quantises and requires a calibration set")

        out_path = ctx.out_dir / f"{ctx.model}{self.artifact_suffix}"
        saved = self._to_saved_model(ctx)

        # The CPU-side TFLite model is kept: it is the reference for measuring how much the
        # accelerator actually contributes, and the input the compiler consumed.
        tflite_path = ctx.out_dir / f"{ctx.model}_int8.tflite"
        info = self._to_int8_tflite(ctx, saved, tflite_path)

        # -s prints the operation-mapping summary. The compiler names its output
        # <stem>_edgetpu.tflite, which is exactly artifact_suffix, so no rename is needed.
        result = run_logged(
            ["edgetpu_compiler", "-s", "-o", str(ctx.out_dir), str(tflite_path)],
            ctx.log_path("edgetpu"))
        stats = parse_compiler_log(result.output)

        if not result.ok or not out_path.exists():
            raise ExportError(
                f"edgetpu_compiler failed (exit {result.returncode}). "
                f"{stats.get('unsupported_notes') or ''} Tail: {result.tail(300)}")

        row: dict[str, Any] = {
            "precision": "int8-full",
            "calib_n": int(len(ctx.calibration)),
            "tflite_mb": round(tflite_path.stat().st_size / 2 ** 20, 3),
            "compiler_log": str(ctx.paths.relative(result.log_path)),
            **info, **stats,
        }

        # A model that compiles but runs mostly on the host is not a failure; it is a finding.
        # It must be loud, or its latency would be misread as the accelerator being slow.
        frac = stats.get("tpu_frac")
        if frac is not None and frac < 0.95:
            row["warning"] = (f"only {frac:.0%} of operations mapped to the Edge TPU; "
                              f"{stats.get('ops_cpu')} run on the host CPU")
        # The accelerator holds roughly 8 MB of on-chip memory. A model that exceeds it streams
        # weights from the host every inference, which costs far more than the size suggests.
        if stats.get("off_chip_mb"):
            row["warning"] = ((row.get("warning", "") + "; ") if row.get("warning") else "") + \
                (f"{stats['off_chip_mb']} MiB of parameters stream from the host each "
                 f"inference (on-chip memory exceeded)")
        return row