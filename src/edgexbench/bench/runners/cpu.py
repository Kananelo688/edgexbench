"""
FILENAME:       src/edgexbench/bench/runners/cpu.py
DESCRIPTION:    CPU runner for the Raspberry Pi 5 and any x86 host, dispatching on artefact type.

                The CPU is the baseline every accelerator is measured against, so it is the one
                runner where the thread count must be stated. A four-core Pi 5 left to a
                runtime's defaults may use one thread or four depending on the package build,
                and the resulting baseline would differ between platforms for a reason nothing
                in the results records. The thread count is therefore explicit and written into
                every row.

                Two artefact types are handled because the CPU target may emit either: .onnx
                through ONNX Runtime, and .tflite through the TFLite interpreter. A TFLite INT8
                graph on the Pi is the fair counterpart to the Edge TPU's graph; an FP32 ONNX is
                the fair counterpart to nothing and is useful mainly as an upper bound.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-20
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from edgexbench.bench.runner import (PostprocessSpec, PreprocessSpec, Runner, RunnerError,
                                     RunnerInfo)

# Default to every core. Stated rather than inherited, and recorded in the ledger.
DEFAULT_THREADS: int = os.cpu_count() or 4


class CPURunner(Runner):
    """An ONNX or TFLite graph on the host CPU."""

    platform = "cpu"

    def __init__(self, artifact: Path, preprocess: PreprocessSpec | None = None,
                 postprocess: PostprocessSpec | None = None,
                 threads: int = DEFAULT_THREADS) -> None:
        """Prepare to load one graph.

        Args:
            artifact: Path of a .onnx or .tflite file.
            preprocess: Preprocessing spec; defaults are chosen from the artefact type at load.
            postprocess: Postprocessing spec.
            threads: Intra-op thread count, recorded in the results.
        """
        super().__init__(artifact, preprocess or PreprocessSpec(), postprocess
                         or PostprocessSpec())
        self.threads = max(1, int(threads))
        self._kind = ""
        self._session: Any = None
        self._interp: Any = None
        self._in: dict[str, Any] = {}
        self._out: dict[str, Any] = {}
        self._input_name = ""

    def load(self) -> RunnerInfo:
        """Load the artefact with the runtime matching its extension.

        Returns:
            What was loaded, including the execution provider actually selected.

        Raises:
            RunnerError: If the extension is unrecognised or the runtime is unavailable.
        """
        suffix = self.artifact.suffix.lower()
        if suffix == ".onnx":
            return self._load_onnx()
        if suffix == ".tflite":
            return self._load_tflite()
        raise RunnerError(f"unrecognised CPU artefact {self.artifact.name}; expected .onnx "
                          f"or .tflite")

    def _load_onnx(self) -> RunnerInfo:
        """Open an ONNX Runtime session pinned to the CPU provider.

        Returns:
            What was loaded.

        Raises:
            RunnerError: If onnxruntime is unavailable, or lands on a provider other than the
                CPU one. A session that quietly picked an accelerator provider would not be a
                CPU baseline.
        """
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RunnerError(f"onnxruntime is not importable: {exc}") from exc

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        try:
            self._session = ort.InferenceSession(str(self.artifact), sess_options=options,
                                                 providers=["CPUExecutionProvider"])
        except Exception as exc:                            # noqa: BLE001 - ort raises broadly
            raise RunnerError(f"{self.artifact.name} would not load: "
                              f"{type(exc).__name__}: {exc}") from exc

        providers = self._session.get_providers()
        if providers[:1] != ["CPUExecutionProvider"]:
            raise RunnerError(f"session landed on {providers}; refusing to report this as a "
                              f"CPU baseline")

        self._kind = "onnx"
        spec_in = self._session.get_inputs()[0]
        spec_out = self._session.get_outputs()[0]
        self._input_name = spec_in.name
        self.pre_spec = PreprocessSpec(normalise=True, layout="NCHW", dtype="float32")

        info = RunnerInfo(platform=self.platform, device=f"cpu x{self.threads}",
                          backend=f"onnxruntime {ort.__version__} CPUExecutionProvider",
                          input_shape=tuple(d if isinstance(d, int) else -1
                                            for d in spec_in.shape),
                          output_shape=tuple(d if isinstance(d, int) else -1
                                             for d in spec_out.shape),
                          extra={"threads": self.threads, "providers": ",".join(providers),
                                 "artefact_kind": "onnx"})
        info.__dict__.update(self.describe_artifact())
        return info

    def _load_tflite(self) -> RunnerInfo:
        """Open a TFLite interpreter on the CPU.

        Returns:
            What was loaded, recording whether the graph is quantised.

        Raises:
            RunnerError: If no TFLite runtime is importable or the graph will not allocate.
        """
        backend = ""
        interpreter_cls: Any = None
        try:
            from tflite_runtime.interpreter import Interpreter
            import tflite_runtime
            interpreter_cls = Interpreter
            backend = f"tflite_runtime {tflite_runtime.__version__}"
        except ImportError:
            try:
                import tensorflow as tf
                interpreter_cls = tf.lite.Interpreter
                backend = f"tensorflow {tf.__version__}"
            except ImportError as exc:
                raise RunnerError("neither tflite_runtime nor tensorflow is importable") from exc

        try:
            self._interp = interpreter_cls(model_path=str(self.artifact),
                                           num_threads=self.threads)
            self._interp.allocate_tensors()
        except (ValueError, RuntimeError) as exc:
            raise RunnerError(f"{self.artifact.name} would not allocate: {exc}") from exc

        self._kind = "tflite"
        self._in = self._interp.get_input_details()[0]
        self._out = self._interp.get_output_details()[0]

        quantised = np.dtype(self._in["dtype"]) == np.uint8
        self.pre_spec = PreprocessSpec(normalise=not quantised,
                                       layout="NHWC",
                                       dtype=np.dtype(self._in["dtype"]).name)
        scale, zero_point = (self._out.get("quantization") or (0.0, 0))[:2]
        self.post_spec = PostprocessSpec(dequantise=bool(scale), scale=float(scale or 1.0),
                                         zero_point=int(zero_point),
                                         flatten=self.post_spec.flatten,
                                         squeeze_axes=self.post_spec.squeeze_axes,
                                         graph_truncated=self.post_spec.graph_truncated)

        info = RunnerInfo(platform=self.platform, device=f"cpu x{self.threads}",
                          backend=backend,
                          input_shape=tuple(int(d) for d in self._in["shape"]),
                          output_shape=tuple(int(d) for d in self._out["shape"]),
                          extra={"threads": self.threads, "artefact_kind": "tflite",
                                 "input_dtype": np.dtype(self._in["dtype"]).name,
                                 "quantised": quantised,
                                 "output_scale": self.post_spec.scale,
                                 "output_zero_point": self.post_spec.zero_point,
                                 "delegate": "none (XNNPACK as built into the runtime)"})
        info.__dict__.update(self.describe_artifact())
        return info

    def preprocess(self, images: np.ndarray) -> Any:
        """Convert raw uint8 NHWC into whichever form the loaded graph expects.

        Args:
            images: uint8 array, NHWC.

        Returns:
            A float NCHW array for ONNX, or a contiguous NHWC array for TFLite.

        Raises:
            RunnerError: If the calibration transform cannot be imported for the ONNX path.
        """
        if self._kind == "onnx":
            try:
                from edgexbench.export.calibration import to_nchw_float
            except ImportError as exc:
                raise RunnerError(f"cannot import the calibration transform: {exc}") from exc
            return np.ascontiguousarray(to_nchw_float(images).astype(np.float32))

        dtype = np.dtype(self._in["dtype"])
        if dtype == np.uint8:
            return np.ascontiguousarray(images.astype(dtype, copy=False))
        try:
            from edgexbench.export.calibration import to_nchw_float
        except ImportError as exc:
            raise RunnerError(f"cannot import the calibration transform: {exc}") from exc
        # A float TFLite graph still wants NHWC, so the NCHW produced for the ONNX path is
        # transposed back rather than reimplementing the normalisation a second way.
        return np.ascontiguousarray(to_nchw_float(images).transpose(0, 2, 3, 1).astype(dtype))

    def infer(self, prepared: Any) -> Any:
        """Run one inference.

        Args:
            prepared: The output of preprocess().

        Returns:
            The raw output tensor.

        Raises:
            RunnerError: If inference fails.
        """
        try:
            if self._kind == "onnx":
                return self._session.run(None, {self._input_name: prepared})[0]
            self._interp.set_tensor(self._in["index"], prepared)
            self._interp.invoke()
            return self._interp.get_tensor(self._out["index"])
        except Exception as exc:                            # noqa: BLE001 - runtimes raise broadly
            raise RunnerError(f"CPU inference failed: {type(exc).__name__}: {exc}") from exc

    def postprocess(self, raw: Any) -> np.ndarray:
        """Dequantise and flatten the output on the host.

        Args:
            raw: The raw output tensor.

        Returns:
            float32 logits of shape (batch, classes).

        Raises:
            None.
        """
        values = np.asarray(raw, dtype=np.float32)
        if self.post_spec.dequantise:
            values = (values - self.post_spec.zero_point) * self.post_spec.scale
        for axis in sorted(self.post_spec.squeeze_axes, reverse=True):
            if values.shape[axis] == 1:
                values = np.squeeze(values, axis=axis)
        if self.post_spec.flatten or values.ndim > 2:
            values = values.reshape(values.shape[0], -1)
        return values

    def close(self) -> None:
        """Release the session or interpreter.

        Returns:
            None.

        Raises:
            None.
        """
        self._session = None
        self._interp = None