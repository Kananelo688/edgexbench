"""
FILENAME:       src/edgexbench/bench/runners/tpu.py
DESCRIPTION:    Coral Edge TPU runner, executing a compiled INT8 TFLite graph.

                The one failure this runner is built to prevent is a silent fall-back to CPU.
                A tflite interpreter whose Edge TPU delegate did not load runs the same file
                perfectly well on the host, several times slower, and reports nothing. Those
                numbers would enter the study as Edge TPU latencies. The delegate is therefore
                mandatory here: if it will not load, the runner raises rather than measuring.

                Preprocessing is the identity. An Edge TPU graph takes quantised uint8 NHWC, and
                the validation cache is already uint8 NHWC at the target resolution, so the host
                does a dtype check and nothing else. That is not an oversight — it is the reason
                the Edge TPU's preprocessing column is near zero while the Jetson's is not, and
                the comparison only means something if both are measured the same way.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-20
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from edgexbench.bench.runner import (PostprocessSpec, PreprocessSpec, Runner, RunnerError,
                                     RunnerInfo)

# Shared object shipped by libedgetpu. The ".1" suffix is the ABI version, not a file revision.
EDGETPU_LIBRARY: str = "libedgetpu.so.1"


def _load_interpreter_class() -> tuple[Any, Any, str]:
    """Find a TFLite interpreter and delegate loader.

    tflite_runtime is preferred: it is what a Coral deployment actually installs, and it avoids
    pulling the full TensorFlow stack onto a Raspberry Pi. Full TensorFlow is accepted as a
    fallback because the development machines have it.

    Returns:
        A tuple of (Interpreter class, load_delegate callable, backend description).

    Raises:
        RunnerError: If neither package is importable.
    """
    try:
        from tflite_runtime.interpreter import Interpreter, load_delegate
        import tflite_runtime
        return Interpreter, load_delegate, f"tflite_runtime {tflite_runtime.__version__}"
    except ImportError:
        pass
    try:
        import tensorflow as tf
        return (tf.lite.Interpreter, tf.lite.experimental.load_delegate,
                f"tensorflow {tf.__version__}")
    except ImportError as exc:
        raise RunnerError("neither tflite_runtime nor tensorflow is importable; the Edge TPU "
                          "runner needs one of them") from exc


class EdgeTPURunner(Runner):
    """A compiled INT8 TFLite graph on a Coral Edge TPU."""

    platform = "tpu"

    def __init__(self, artifact: Path, preprocess: PreprocessSpec | None = None,
                 postprocess: PostprocessSpec | None = None) -> None:
        """Prepare to load one compiled graph.

        Args:
            artifact: Path of the _edgetpu.tflite file.
            preprocess: Preprocessing spec; the Edge TPU default is raw uint8 NHWC.
            postprocess: Postprocessing spec; the output scale and zero point are read from the
                graph at load time and override whatever is passed here.
        """
        super().__init__(artifact,
                         preprocess or PreprocessSpec(normalise=False, layout="NHWC",
                                                      dtype="uint8"),
                         postprocess or PostprocessSpec(dequantise=True))
        self._interp: Any = None
        self._in: dict[str, Any] = {}
        self._out: dict[str, Any] = {}

    def load(self) -> RunnerInfo:
        """Load the graph with the Edge TPU delegate attached.

        Returns:
            What was loaded, recording that the delegate is in use.

        Raises:
            RunnerError: If the delegate will not load, or the graph will not allocate. The
                delegate failure is fatal by design; running the graph on the host instead
                would produce a plausible number that is not an Edge TPU measurement.
        """
        interpreter_cls, load_delegate, backend = _load_interpreter_class()

        try:
            delegate = load_delegate(EDGETPU_LIBRARY)
        except (ValueError, OSError) as exc:
            raise RunnerError(
                f"could not load the Edge TPU delegate {EDGETPU_LIBRARY}: {exc}. Check that "
                f"libedgetpu is installed and the device is present (lsusb, or lspci for the "
                f"PCIe module). Refusing to measure: without the delegate this graph would run "
                f"on the host CPU and the result would not be an Edge TPU latency.") from exc

        try:
            self._interp = interpreter_cls(model_path=str(self.artifact),
                                           experimental_delegates=[delegate])
            self._interp.allocate_tensors()
        except (ValueError, RuntimeError) as exc:
            raise RunnerError(f"{self.artifact.name} would not allocate: {exc}") from exc

        self._in = self._interp.get_input_details()[0]
        self._out = self._interp.get_output_details()[0]

        scale, zero_point = (self._out.get("quantization") or (0.0, 0))[:2]
        self.post_spec = PostprocessSpec(dequantise=bool(scale),
                                         scale=float(scale or 1.0),
                                         zero_point=int(zero_point),
                                         flatten=self.post_spec.flatten,
                                         squeeze_axes=self.post_spec.squeeze_axes,
                                         graph_truncated=self.post_spec.graph_truncated)

        info = RunnerInfo(platform=self.platform, device=f"edgetpu ({EDGETPU_LIBRARY})",
                          backend=backend,
                          input_shape=tuple(int(d) for d in self._in["shape"]),
                          output_shape=tuple(int(d) for d in self._out["shape"]),
                          extra={"delegate": EDGETPU_LIBRARY,
                                 "input_dtype": np.dtype(self._in["dtype"]).name,
                                 "output_dtype": np.dtype(self._out["dtype"]).name,
                                 "output_scale": self.post_spec.scale,
                                 "output_zero_point": self.post_spec.zero_point})
        info.__dict__.update(self.describe_artifact())
        return info

    def preprocess(self, images: np.ndarray) -> np.ndarray:
        """Check geometry and dtype; the Edge TPU takes the pixels as they are.

        Args:
            images: uint8 array, NHWC.

        Returns:
            A contiguous array in the graph's input dtype.

        Raises:
            RunnerError: If the image geometry does not match the graph's input.
        """
        wanted = tuple(int(d) for d in self._in["shape"])
        if tuple(images.shape) != wanted:
            raise RunnerError(f"input is {images.shape}, graph expects {wanted}")
        dtype = np.dtype(self._in["dtype"])
        return np.ascontiguousarray(images if images.dtype == dtype else images.astype(dtype))

    def infer(self, prepared: np.ndarray) -> np.ndarray:
        """Run one inference on the Edge TPU.

        Args:
            prepared: The output of preprocess().

        Returns:
            The raw quantised output tensor.

        Raises:
            RunnerError: If invocation fails.
        """
        try:
            self._interp.set_tensor(self._in["index"], prepared)
            self._interp.invoke()
            return self._interp.get_tensor(self._out["index"])
        except (ValueError, RuntimeError) as exc:
            raise RunnerError(f"Edge TPU invoke failed: {exc}") from exc

    def postprocess(self, raw: np.ndarray) -> np.ndarray:
        """Dequantise the output into logits on the host.

        Args:
            raw: The quantised output tensor.

        Returns:
            float32 logits of shape (batch, classes).

        Raises:
            None.
        """
        values = np.asarray(raw, dtype=np.float32)
        if self.post_spec.dequantise:
            values = (values - self.post_spec.zero_point) * self.post_spec.scale
        for axis in sorted(self.post_spec.squeeze_axes, reverse=True):
            values = np.squeeze(values, axis=axis)
        if self.post_spec.flatten:
            values = values.reshape(values.shape[0], -1)
        return values

    def close(self) -> None:
        """Release the interpreter and with it the delegate.

        Returns:
            None.

        Raises:
            None.
        """
        self._interp = None