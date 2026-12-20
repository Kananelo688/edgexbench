"""
FILENAME:       src/edgexbench/bench/runners/hailo.py
DESCRIPTION:    Hailo-8 runner, executing a compiled HEF through HailoRT.

                Two things are arranged deliberately.

                First, the device is configured and the network group ACTIVATED once, at load,
                and held open for the runner's lifetime through an ExitStack. HailoRT's examples
                activate inside a `with` block around the inference call; doing that here would
                charge device configuration to every iteration and report a latency an order of
                magnitude too high.

                Second, the output vstream is requested as UINT8 and dequantised by this runner
                on the host, matching what the Edge TPU runner does. HailoRT will happily
                dequantise for you by giving the vstream a FLOAT32 format, but then one platform
                has its output conversion inside the library and the other has it on the host,
                and the post-processing column stops meaning the same thing on both. Where the
                quantisation parameters cannot be read, the runner falls back to FLOAT32 vstreams
                and RECORDS that it did, so the asymmetry is visible rather than assumed away.

                NOTE: UNVERIFIED against hardware. The HailoRT Python API has changed across 4.x
                releases. If load() raises on an import or an attribute, check this against
                `python -c "import hailo_platform; help(hailo_platform)"` on the installed
                version before changing anything else.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-20
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np

from edgexbench.bench.runner import (PostprocessSpec, PreprocessSpec, Runner, RunnerError,
                                     RunnerInfo)


class HailoRunner(Runner):
    """A compiled HEF on a Hailo-8 accelerator."""

    platform = "hailo"

    def __init__(self, artifact: Path, preprocess: PreprocessSpec | None = None,
                 postprocess: PostprocessSpec | None = None) -> None:
        """Prepare to load one HEF.

        Args:
            artifact: Path of the .hef file.
            preprocess: Preprocessing spec; the Hailo default is raw uint8 NHWC.
            postprocess: Postprocessing spec. `graph_truncated` matters here: the SqueezeNets
                are compiled with end_node_names terminating at AdaptiveAveragePool, so their
                trailing flatten must happen on the host.
        """
        super().__init__(artifact,
                         preprocess or PreprocessSpec(normalise=False, layout="NHWC",
                                                      dtype="uint8"),
                         postprocess or PostprocessSpec())
        self._stack = contextlib.ExitStack()
        self._pipeline: Any = None
        self._input_name = ""
        self._output_name = ""
        self._host_dequant = False

    def load(self) -> RunnerInfo:
        """Configure the device, activate the network group and open the inference pipeline.

        Returns:
            What was loaded, including whether dequantisation is on the host or in HailoRT.

        Raises:
            RunnerError: If HailoRT is unavailable or the device will not configure.
        """
        try:
            from hailo_platform import (HEF, VDevice, ConfigureParams, HailoStreamInterface,
                                        InputVStreamParams, OutputVStreamParams, InferVStreams,
                                        FormatType)
        except ImportError as exc:
            raise RunnerError(f"hailo_platform is not importable: {exc}. Activate the HailoRT "
                              f"virtual environment on the host carrying the Hailo-8.") from exc

        try:
            hef = HEF(str(self.artifact))
            device = self._stack.enter_context(VDevice())
            params = ConfigureParams.create_from_hef(hef,
                                                     interface=HailoStreamInterface.PCIe)
            network_group = device.configure(hef, params)[0]
        except Exception as exc:                            # noqa: BLE001 - vendor exceptions vary
            raise RunnerError(f"HailoRT would not configure {self.artifact.name}: "
                              f"{type(exc).__name__}: {exc}") from exc

        in_info = hef.get_input_vstream_infos()[0]
        out_info = hef.get_output_vstream_infos()[0]
        self._input_name, self._output_name = in_info.name, out_info.name

        # Prefer host dequantisation so the post-processing column measures the same work as on
        # the Edge TPU. Where the parameters are not exposed, fall back and say so.
        scale, zero_point = 1.0, 0
        try:
            scale = float(out_info.quant_info.qp_scale)
            zero_point = int(out_info.quant_info.qp_zp)
            self._host_dequant = True
        except Exception:                                   # noqa: BLE001 - optional in some builds
            self._host_dequant = False

        out_format = FormatType.UINT8 if self._host_dequant else FormatType.FLOAT32
        try:
            self._stack.enter_context(network_group.activate(network_group.create_params()))
            in_params = InputVStreamParams.make(network_group, format_type=FormatType.UINT8)
            out_params = OutputVStreamParams.make(network_group, format_type=out_format)
            self._pipeline = self._stack.enter_context(
                InferVStreams(network_group, in_params, out_params))
        except Exception as exc:                            # noqa: BLE001 - vendor exceptions vary
            self._stack.close()
            raise RunnerError(f"HailoRT would not open an inference pipeline: "
                              f"{type(exc).__name__}: {exc}") from exc

        self.post_spec = PostprocessSpec(dequantise=self._host_dequant,
                                         scale=scale, zero_point=zero_point,
                                         flatten=self.post_spec.flatten,
                                         squeeze_axes=self.post_spec.squeeze_axes,
                                         graph_truncated=self.post_spec.graph_truncated)

        info = RunnerInfo(platform=self.platform, device="hailo-8 (PCIe)",
                          backend=self._hailort_version(),
                          input_shape=tuple(int(d) for d in in_info.shape),
                          output_shape=tuple(int(d) for d in out_info.shape),
                          extra={"input_vstream": self._input_name,
                                 "output_vstream": self._output_name,
                                 "output_format": str(out_format),
                                 "dequantised_by": "host" if self._host_dequant else "hailort",
                                 "output_scale": scale,
                                 "output_zero_point": zero_point,
                                 "graph_truncated": self.post_spec.graph_truncated})
        info.__dict__.update(self.describe_artifact())
        return info

    @staticmethod
    def _hailort_version() -> str:
        """Report the installed HailoRT version.

        Returns:
            A backend description, degrading to the bare package name when the version is not
            exposed.

        Raises:
            None.
        """
        try:
            import hailo_platform
            return f"hailort {getattr(hailo_platform, '__version__', 'unknown')}"
        except ImportError:
            return "hailort unknown"

    def preprocess(self, images: np.ndarray) -> dict[str, np.ndarray]:
        """Wrap raw uint8 NHWC pixels as the pipeline's input mapping.

        Args:
            images: uint8 array, NHWC.

        Returns:
            Mapping of input vstream name to a contiguous uint8 array.

        Raises:
            None.
        """
        batch = np.ascontiguousarray(images if images.dtype == np.uint8
                                     else images.astype(np.uint8))
        return {self._input_name: batch}

    def infer(self, prepared: dict[str, np.ndarray]) -> Any:
        """Run one inference through the open pipeline.

        Args:
            prepared: The output of preprocess().

        Returns:
            The raw result mapping returned by HailoRT.

        Raises:
            RunnerError: If inference fails.
        """
        try:
            return self._pipeline.infer(prepared)
        except Exception as exc:                            # noqa: BLE001 - vendor exceptions vary
            raise RunnerError(f"Hailo inference failed: {type(exc).__name__}: {exc}") from exc

    def postprocess(self, raw: Any) -> np.ndarray:
        """Dequantise and flatten the output on the host.

        The flatten is not cosmetic. SqueezeNet is compiled with the graph terminated at
        AdaptiveAveragePool because the trailing torch.flatten has no consumer for the Hailo
        parser to fold it into, so the output arrives with its 1x1 spatial dimensions intact and
        the host must remove them. Without this the logits have the wrong rank and the accuracy
        figure is meaningless.

        Args:
            raw: The result mapping from infer().

        Returns:
            float32 logits of shape (batch, classes).

        Raises:
            RunnerError: If the expected output stream is absent.
        """
        try:
            values = np.asarray(raw[self._output_name], dtype=np.float32)
        except (KeyError, TypeError) as exc:
            raise RunnerError(f"output stream {self._output_name!r} not in the Hailo result: "
                              f"{exc}") from exc

        if self.post_spec.dequantise:
            values = (values - self.post_spec.zero_point) * self.post_spec.scale
        for axis in sorted(self.post_spec.squeeze_axes, reverse=True):
            if values.shape[axis] == 1:
                values = np.squeeze(values, axis=axis)
        if self.post_spec.flatten or values.ndim > 2:
            values = values.reshape(values.shape[0], -1)
        return values

    def close(self) -> None:
        """Close the pipeline, deactivate the network group and release the device.

        Returns:
            None.

        Raises:
            None.
        """
        # SAFETY: the stack unwinds in reverse, so the pipeline closes before the activation is
        # released and the activation before the device. Leaving a VDevice open blocks the next
        # model from configuring.
        with contextlib.suppress(Exception):
            self._stack.close()
        self._pipeline = None