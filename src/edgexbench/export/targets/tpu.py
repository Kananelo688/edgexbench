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
                                    ensure_onnx2tf_sample_data, have_command, have_module,
                                    module_version, run_logged)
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


def savedmodel_producer(saved: Path) -> str:
    """Read the TensorFlow version that wrote a SavedModel, without loading its graph.

    The version is recorded in the SavedModel's own protobuf, so it can be read before any
    attempt to deserialise the graph. That matters because a graph written by a newer
    TensorFlow fails at load with an unregistered-operation error naming an internal op, which
    says nothing about the model and sends the reader looking for an architectural fault.

    Args:
        saved: SavedModel directory.

    Returns:
        The producer version string, or an empty string when it cannot be read.
    """
    try:
        from tensorflow.core.protobuf import saved_model_pb2

        proto = saved_model_pb2.SavedModel()
        proto.ParseFromString((saved / "saved_model.pb").read_bytes())
        return proto.meta_graphs[0].meta_info_def.tensorflow_version or ""
    except Exception:
        return ""


def _onnx2tf_version(module: Any | None) -> str:
    """Report the installed onnx2tf version.

    The attribute is read first, then distribution metadata. Older onnx2tf builds export no
    __version__, which is why every manifest written before this recorded "unknown" - leaving
    the converter that produced a batch of artefacts unidentifiable, and its failures
    uncitable. Metadata exists whether or not the package exports the attribute.

    Args:
        module: The imported onnx2tf module, or None when it could not be imported.

    Returns:
        A version string, or "absent" when the package is not installed.
    """
    version = getattr(module, "__version__", None) if module is not None else None
    if version:
        return str(version)
    try:
        from importlib.metadata import PackageNotFoundError, version as dist_version
        try:
            return dist_version("onnx2tf")
        except PackageNotFoundError:
            return "absent"
    except Exception:
        return "unknown"


class TpuTarget(ExportTarget):
    """Coral Edge TPU, via onnx2tf and the Edge TPU compiler."""

    name = "tpu"
    artifact_suffix = "_edgetpu.tflite"
    needs_calibration = True
    description = "Coral Edge TPU — onnx2tf, full-integer TFLite, edgetpu_compiler"

    # The chain splits cleanly at the SavedModel and at the quantised TFLite, both of which
    # survive on disk and can be picked up by a later invocation. Stopping after the compiler
    # is not offered: that is an ordinary complete run.
    stages = ("onnx2tf", "quantize")

    def __init__(self, stop_after: str | None = None) -> None:
        """Construct the target, recording how far this invocation will run.

        The stage is needed before any model is processed, because which tools are mandatory
        depends on which stages will be reached.

        Args:
            stop_after: Stage name from stages, or None to run the chain through.

        Returns:
            None.
        """
        self.stop_after = stop_after

    def check_toolchain(self) -> dict[str, Any]:
        """Verify the tools needed for the stages this invocation will run.

        The requirement is scoped to the stages ahead, so that a stage can be run in an
        environment holding only its own dependencies - which is the point of --stop. onnx2tf
        is reported but never mandatory: on a resumed run an existing SavedModel means it is
        never invoked, and that cannot be known until each model is examined, so its absence is
        raised per model at the point of use instead.

        Returns:
            Mapping describing the detected toolchain.

        Raises:
            ToolchainError: If a tool required by the stages ahead is missing or broken.
        """
        from edgexbench.export.base import import_or_none

        will_compile = self.stop_after is None

        missing = []
        if will_compile and not have_command("edgetpu_compiler"):
            missing.append("edgetpu_compiler not on PATH "
                           "(apt install edgetpu-compiler; x86_64 Linux only)")

        # Imported, not merely located: TensorFlow's binary extensions fail at import time when
        # built against a different NumPy, and that must stop the run here rather than after
        # the ONNX stage. Every remaining stage needs it.
        tf, tf_err = import_or_none("tensorflow")
        if tf is None:
            missing.append(f"tensorflow is installed but fails to import -> {tf_err}")

        o2t, o2t_err = import_or_none("onnx2tf")
        if self.stop_after == "onnx2tf" and not have_command("onnx2tf"):
            missing.append("onnx2tf CLI not on PATH (pip install onnx2tf)")
        if self.stop_after == "onnx2tf" and o2t is None:
            missing.append(f"onnx2tf is installed but fails to import -> {o2t_err}")

        if missing:
            raise ToolchainError(
                "Edge TPU toolchain incomplete:\n  - " + "\n  - ".join(missing) +
                "\n\nSee the target's host note for the full environment recipe.")

        import numpy
        # onnxsim is reported even though it is optional: whether a graph was simplified
        # changes what onnx2tf produces, so an artefact set is only interpretable alongside
        # the knowledge of whether the simplifier was present when it was built.
        sim, _ = import_or_none("onnxsim")
        return {"tensorflow": getattr(tf, "__version__", "unknown"),
                "onnx2tf": _onnx2tf_version(o2t),
                "onnx2tf_cli": shutil.which("onnx2tf") or "absent",
                "onnxsim": getattr(sim, "__version__", "absent" if sim is None else "unknown"),
                "numpy": numpy.__version__,
                "edgetpu_compiler": shutil.which("edgetpu_compiler") or "absent",
                "stages_run": "all" if will_compile else f"through {self.stop_after}"}

    def host_note(self) -> str:
        """Describe where this target may be built.

        Returns:
            A note on the host requirement.
        """
        return ("x86_64 Linux only: edgetpu_compiler has no ARM build, so this cannot run on "
                "the Raspberry Pi that hosts the accelerator. Build here, copy the .tflite over.")
    
    def _simplify(self, ctx: ExportContext) -> Path:
        """Simplify the ONNX graph before converting, when the simplifier is available.

        Args:
            ctx: Export context.
        Returns:
            Path of the simplified ONNX graph, or the original if simplification is unavailable.
        """
        # Whether simplification ran is recorded, and announced when it does not. It is not a
        # cosmetic optimisation: constant-folding an inert channel slice is the difference
        # between a graph onnx2tf converts and one it collapses to a zero dimension. Skipping
        # it silently in an environment that lacks onnxsim would make that environment's
        # artefacts incomparable with the rest, with nothing in the ledger to show why.
        if ctx.option("no_simplify"):
            ctx.measure(onnx_simplified=False, simplify_skipped="disabled by --no-simplify")
            return ctx.onnx_path

        if not have_module("onnxsim"):
            print("      onnxsim is not installed; converting the ORIGINAL graph. Artefacts "
                  "from this run are not comparable with simplified ones (pip install onnxsim)")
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

        # A SavedModel left by an earlier --stop run is reused rather than destroyed: it may
        # have been produced under a different TensorFlow than the one running now, which is
        # the whole reason for stopping here. Reuse is refused when the source graph is newer,
        # because then the intermediate describes a model that no longer exists. In an ordinary
        # run the work directory has already been deleted, so this never triggers.
        marker = saved / "saved_model.pb"
        if marker.exists():
            if marker.stat().st_mtime >= ctx.onnx_path.stat().st_mtime:
                # The producing TensorFlow is recorded but not judged. A SavedModel written by
                # a newer TensorFlow may still load, and refusing one on version alone blocks
                # a split that works; where it genuinely cannot be loaded, the loader says so
                # and this column names the reason without having to guess at it.
                producer = savedmodel_producer(saved)
                print(f"      reusing existing SavedModel ({saved.name}"
                      f"{f', written by TF {producer}' if producer else ''})")
                ctx.measure(saved_model_reused=True, saved_model_producer=producer)
                return saved
            print("      rebuilding SavedModel: it is older than its ONNX graph")
        if saved.exists():
            shutil.rmtree(saved, ignore_errors=True)

        # Deferred to the point of use rather than checked once up front: a resumed run that
        # reuses every SavedModel never invokes the converter, so demanding it at startup would
        # block exactly the split this stage exists to allow.
        if not have_command("onnx2tf"):
            raise ExportError(
                "onnx2tf is not on PATH and no reusable SavedModel exists for this model. "
                "Either install it here, or run --stop onnx2tf in an environment that has it "
                "and re-run this command with --keep-intermediate preserved.")

        # onnx2tf resolves its sample-data file relative to the working directory, so the
        # converter is run inside the per-model work directory where we have placed it. The
        # -i and -o paths are absolute, so the change of directory affects nothing else.
        sample_path, created = ensure_onnx2tf_sample_data(ctx.work_dir)
        if created:
            print(f"      wrote {sample_path.name} (synthetic; avoids onnx2tf's download)")
        onnx_path = self._simplify(ctx)
        result = run_logged(
            ["onnx2tf", "-i", str(onnx_path), "-o", str(saved),
             "-osd",     # emit a SavedModel, not only the converter's own TFLite files
             "-coion",   # keep the original input and output names so later stages match
             "-n"],      # non-verbose
            ctx.log_path("onnx2tf"),
            cwd=ctx.work_dir)
        # The directory alone is not evidence of success: onnx2tf creates it before writing,
        # and can exit zero having left it empty. Checking for the graph file itself turns a
        # confusing failure two stages later - the TFLite converter reporting a missing
        # SavedModel - into a failure here, where the transcript that explains it is.
        if not result.ok or not (saved / "saved_model.pb").exists():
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

                # XNNPACK is the default delegate and can refuse a graph it would never be asked to
        # run here; this interpreter exists only to read tensor dtypes. Delegates are disabled,
        # and a failed inspection must not fail an otherwise-good conversion.
        try:
            interpreter = tf.lite.Interpreter(
                model_path=str(out), experimental_delegates=[])
            interpreter.allocate_tensors()
            details = interpreter.get_tensor_details()
            n_float = sum(1 for d in details if d["dtype"] in (np.float32, np.float16))
            info = {"tflite_tensors": len(details),
                    "tflite_int8_tensors": sum(1 for d in details if d["dtype"] == np.int8),
                    "tflite_float_tensors": n_float,
                    "tflite_input_dtype": interpreter.get_input_details()[0]["dtype"].__name__}
        except Exception as exc:
            info = {"tflite_inspect_error": f"{type(exc).__name__}: {exc}"[:200]}
        info["tensorflow"] = tf.__version__
        ctx.measure(**info)
        return info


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

        # ---- stage 1: ONNX -> TensorFlow SavedModel ----
        saved = self._to_saved_model(ctx)
        ctx.stop_if("onnx2tf", saved)

        # ---- stage 2: SavedModel -> full-integer TFLite ----
        # Kept on disk: it is the CPU-side reference for measuring how much the accelerator
        # actually contributes, and the exact input the compiler consumed.
        tflite_path = ctx.out_dir / f"{ctx.model}_int8.tflite"
        info = self._to_int8_tflite(ctx, saved, tflite_path)
        ctx.measure(tflite_mb=round(tflite_path.stat().st_size / 2 ** 20, 3))
        ctx.stop_if("quantize", tflite_path)

        # ---- stage 3: TFLite -> Edge TPU ----
        # -s prints the operation-mapping summary. The compiler derives its output name from
        # the INPUT stem, so compiling <model>_int8.tflite yields <model>_int8_edgetpu.tflite;
        # it is renamed below to the artefact name the skip rule expects.
        result = run_logged(
            ["edgetpu_compiler", "-s", "-o", str(ctx.out_dir), str(tflite_path)],
            ctx.log_path("edgetpu"))
        stats = parse_compiler_log(result.output)

        if not result.ok:
            raise ExportError(
                f"edgetpu_compiler exited {result.returncode}. "
                f"{stats.get('unsupported_notes') or ''} Tail: {result.tail(300)}")

        produced = ctx.out_dir / f"{tflite_path.stem}_edgetpu.tflite"
        if produced.exists():
            if produced != out_path:
                produced.replace(out_path)
        elif not out_path.exists():
            # Distinguished from a non-zero exit: the compiler reported success but wrote
            # nothing where expected, which means its naming convention has changed.
            candidates = sorted(p.name for p in ctx.out_dir.glob(f"{ctx.model}*_edgetpu.tflite"))
            raise ExportError(
                f"edgetpu_compiler reported success but {produced.name} is absent; "
                f"found instead: {candidates or 'nothing'}")

        # The compiler also writes its own .log beside the artefact; move it under logs/ so the
        # artefact directory holds only deliverables.
        stray = ctx.out_dir / f"{tflite_path.stem}_edgetpu.log"
        if stray.exists():
            stray.replace(ctx.log_dir / f"{ctx.model}.edgetpu_compiler.log")

        row: dict[str, Any] = {
            "precision": "int8-full",
            "calib_n": int(len(ctx.calibration)),
            "tflite_mb": round(tflite_path.stat().st_size / 2 ** 20, 3),
            "compiler_log": str(ctx.paths.relative(result.log_path)),
            "onnx2tf_sample_data": "synthetic (fixed seed; onnx2tf self-check only)",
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