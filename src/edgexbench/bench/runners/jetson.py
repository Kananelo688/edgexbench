"""
FILENAME:       src/edgexbench/bench/runners/jetson.py
DESCRIPTION:    Jetson Orin Nano runner, executing a TensorRT engine.

                Host-to-device and device-to-host transfers are counted INSIDE infer(). They are
                part of what it costs to use the accelerator, every platform here pays an
                equivalent cost, and excluding them would flatter whichever device has the
                slowest bus. What is NOT inside infer() is the normalisation and layout change,
                which stay on the host like every other platform's preprocessing.

                Preprocessing calls the same to_nchw_float used to feed the INT8 calibrator. The
                engine's activation scales were derived from that exact transform, so any other
                preprocessing at inference would evaluate the engine on a distribution it was
                not calibrated for and quietly cost accuracy.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-20
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from edgexbench.bench.runner import (PostprocessSpec, PreprocessSpec, Runner, RunnerError,
                                     RunnerInfo)


class JetsonRunner(Runner):
    """A TensorRT engine on the Orin Nano's GPU."""

    platform = "jetson"

    def __init__(self, artifact: Path, preprocess: PreprocessSpec | None = None,
                 postprocess: PostprocessSpec | None = None) -> None:
        """Prepare to load one engine.

        Args:
            artifact: Path of the .engine file.
            preprocess: Preprocessing spec; the TensorRT default is float NCHW.
            postprocess: Postprocessing spec; normally nothing, as the engine emits logits.
        """
        super().__init__(artifact,
                         preprocess or PreprocessSpec(normalise=True, layout="NCHW",
                                                      dtype="float32"),
                         postprocess or PostprocessSpec())
        self._trt: Any = None
        self._cuda: Any = None
        self._engine: Any = None
        self._context: Any = None
        self._stream: Any = None
        self._bindings: dict[str, dict[str, Any]] = {}
        self._input_name = ""
        self._output_name = ""

    def load(self) -> RunnerInfo:
        """Deserialise the engine and allocate its device buffers.

        Returns:
            What was loaded, including the GPU name reported by the driver.

        Raises:
            RunnerError: If TensorRT or PyCUDA is unavailable, or the engine will not load on
                this machine. An engine built elsewhere fails here, which is the intended
                outcome: engines are not portable across GPU architecture, TensorRT, CUDA or
                driver version.
        """
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401 - establishes the CUDA context
        except ImportError as exc:
            raise RunnerError(f"TensorRT/PyCUDA unavailable: {exc}. This runner must execute "
                              f"ON the Jetson.") from exc

        self._trt, self._cuda = trt, cuda
        logger = trt.Logger(trt.Logger.ERROR)
        trt.init_libnvinfer_plugins(logger, "")

        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(self.artifact.read_bytes())
        if engine is None:
            raise RunnerError(f"{self.artifact.name} would not deserialise; it was most likely "
                              f"built for a different GPU, TensorRT or CUDA version")

        self._engine = engine
        self._context = engine.create_execution_context()
        self._stream = cuda.Stream()

        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            shape = tuple(engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name)))
            is_input = engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            device = cuda.mem_alloc(host.nbytes)
            self._context.set_tensor_address(name, int(device))
            self._bindings[name] = {"shape": shape, "dtype": dtype, "host": host,
                                    "device": device, "input": is_input}
            if is_input:
                self._input_name = name
            else:
                self._output_name = name

        if not self._input_name or not self._output_name:
            raise RunnerError(f"{self.artifact.name} does not expose one input and one output")

        device_name = ""
        try:
            device_name = cuda.Device(0).name()
        except Exception:                                  # noqa: BLE001 - reporting only
            device_name = "cuda:0"

        info = RunnerInfo(platform=self.platform, device=device_name,
                          backend=f"tensorrt {trt.__version__}",
                          input_shape=self._bindings[self._input_name]["shape"],
                          output_shape=self._bindings[self._output_name]["shape"],
                          extra={"input_dtype": str(self._bindings[self._input_name]["dtype"]),
                                 "output_dtype": str(self._bindings[self._output_name]["dtype"]),
                                 "transfers_in_infer": True})
        info.__dict__.update(self.describe_artifact())
        return info

    def preprocess(self, images: np.ndarray) -> np.ndarray:
        """Normalise and transpose raw uint8 NHWC into the engine's float NCHW input.

        Args:
            images: uint8 array, NHWC.

        Returns:
            A contiguous array matching the engine's input dtype.

        Raises:
            RunnerError: If the engine's expected preprocessing cannot be applied.
        """
        try:
            from edgexbench.export.calibration import to_nchw_float
        except ImportError as exc:
            raise RunnerError(f"cannot import the calibration transform: {exc}") from exc

        prepared = to_nchw_float(images)
        wanted = self._bindings[self._input_name]["dtype"]
        if prepared.dtype != wanted:
            prepared = prepared.astype(wanted)
        return np.ascontiguousarray(prepared)

    def infer(self, prepared: np.ndarray) -> np.ndarray:
        """Copy in, execute, copy out, all on the stream.

        Args:
            prepared: The output of preprocess().

        Returns:
            The host output buffer. Its contents are valid only after sync().

        Raises:
            RunnerError: If the engine refuses to enqueue.
        """
        binding_in = self._bindings[self._input_name]
        binding_out = self._bindings[self._output_name]

        binding_in["host"][:] = prepared.ravel()
        self._cuda.memcpy_htod_async(binding_in["device"], binding_in["host"], self._stream)
        if not self._context.execute_async_v3(stream_handle=self._stream.handle):
            raise RunnerError("execute_async_v3 refused the inference")
        self._cuda.memcpy_dtoh_async(binding_out["host"], binding_out["device"], self._stream)
        return binding_out["host"]

    def postprocess(self, raw: np.ndarray) -> np.ndarray:
        """Reshape the output buffer into logits.

        Args:
            raw: The host output buffer, after synchronisation.

        Returns:
            float32 logits of shape (batch, classes).

        Raises:
            None.
        """
        shape = self._bindings[self._output_name]["shape"]
        return np.asarray(raw, dtype=np.float32).reshape(shape)

    def sync(self) -> None:
        """Block until the stream has drained.

        Without this the measured inference time is the time to ENQUEUE the work, which on an
        asynchronous runtime is a small fraction of the time to execute it.

        Returns:
            None.

        Raises:
            None.
        """
        if self._stream is not None:
            self._stream.synchronize()

    def close(self) -> None:
        """Release the device allocations, context and engine.

        Returns:
            None.

        Raises:
            None.
        """
        for binding in self._bindings.values():
            try:
                binding["device"].free()
            except Exception:                              # noqa: BLE001 - teardown is best effort
                pass
        self._bindings.clear()
        self._context = None
        self._engine = None
        self._stream = None