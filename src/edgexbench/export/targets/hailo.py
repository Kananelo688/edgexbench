"""
FILENAME:       src/edgexbench/export/targets/hailo.py

DESCRIPTION:    Hailo-8 target, via the Hailo Dataflow Compiler's three stages:
                parse -> optimize (quantise) -> compile, producing a HEF.
                The stages are kept distinct and their failures labelled separately because
                they mean very different things. A parse failure is an unsupported operator and
                is the clearest possible deployability signal. An optimize failure or a poor
                signal-to-noise ratio means the architecture quantises badly despite compiling.
                A compile failure is a resource-allocation problem, and a model too large for
                one context is split into several that the device swaps at runtime.
AUTHOR:         Kananelo Chabeli

DATE-CREATED:   2026-12-14
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from edgexbench.export.base import (ExportContext, ExportError, ExportTarget, ToolchainError,
                                    have_command, have_module, module_version, run_logged)
from edgexbench.export.calibration import to_nhwc_float

HW_ARCHS: dict[str, str] = {
    "hailo8": "hailo-8",
    "hailo8l": "hailo-8l",
    "hailo8r": "hailo-8r",
    "hailo15h": "hailo-15h",
}
DEFAULT_HW_ARCH = "hailo8"


class HailoTarget(ExportTarget):
    """Hailo-8, via the Hailo Dataflow Compiler."""

    artifact_suffix = ".hef"
    needs_calibration = True
    description = "Hailo-8 — Dataflow Compiler parse, optimize and compile to HEF"

    def __init__(self, hw_arch: str = DEFAULT_HW_ARCH) -> None:
        """Initialise the target for one Hailo device architecture.

        Args:
            hw_arch: Device architecture identifier, for example "hailo8" or "hailo8l".

        Raises:
            ValueError: If the architecture is not recognised.
        """
        if hw_arch not in HW_ARCHS:
            raise ValueError(f"unknown hw_arch {hw_arch!r}; expected one of {sorted(HW_ARCHS)}")
        self.hw_arch = hw_arch
        # The artefact directory encodes the architecture, so binaries for different Hailo
        # devices never overwrite one another and the skip rule treats them independently.
        self.name = HW_ARCHS[hw_arch]
        self.description = f"{hw_arch} Dataflow Compiler parse, optimize and compile to HEF"
    
    def check_toolchain(self) -> dict[str, Any]:
        """Verify the Dataflow Compiler is importable.

        Returns:
            Mapping describing the detected toolchain.

        Raises:
            ToolchainError: If the compiler is not installed.
        """
        if not have_module("hailo_sdk_client"):
            raise ToolchainError(
                "the Hailo Dataflow Compiler is not installed.\n"
                "  It is x86_64 Linux only and is downloaded from the Hailo Developer Zone\n"
                "  (free account required), not from PyPI. Use the release that supports\n"
                "  Hailo-8/8L. This cannot run on the Raspberry Pi hosting the accelerator.")
        return {"hailo_sdk_client": module_version("hailo_sdk_client"),
                "hailortcli": bool(have_command("hailortcli")),
                "hw_arch": self.hw_arch}

    def host_note(self) -> str:
        """Describe where this target may be built.

        Returns:
            A note on the host requirement.
        """
        return ("x86_64 Linux only, and typically in its own virtual environment: the Dataflow "
                "Compiler pins older numpy and protobuf versions that conflict with a modern "
                "PyTorch stack. Build here, copy the .hef to the Pi that hosts the device.")

    def _simplify(self, ctx: ExportContext) -> Path:
        """Simplify the ONNX graph before parsing, when the simplifier is available.

        The Hailo parser is strict about graph shape. Simplification folds constant subgraphs
        and collapses redundant reshape and transpose chains, removing a common class of parse
        failure. It is a semantics-preserving rewrite, so it does not change what is measured,
        but it is a difference from the graph other targets consume and is therefore recorded.

        Args:
            ctx: Export context.

        Returns:
            Path of the simplified graph, or the original when simplification is unavailable.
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
        """Run parse, optimize and compile for one model.

        Args:
            ctx: Export context.

        Returns:
            Extra columns for the results row.

        Raises:
            ExportError: If any stage fails, with the stage named in the message.
        """
        from hailo_sdk_client import ClientRunner

        if ctx.calibration is None:
            raise ExportError("this target quantizes and requires a calibration set")

        out_path = ctx.out_dir / f"{ctx.model}{self.artifact_suffix}"
        source = self._simplify(ctx)
        optimization_level = int(ctx.option("optimization_level", -100))
        compression_level = int(ctx.option("compression_level", 0))

        row: dict[str, Any] = {
            "precision": "int8",
            "hw_arch": self.hw_arch,
            "calib_n": int(len(ctx.calibration)),
            "simplified": source != ctx.onnx_path,
            "optimization_level": optimization_level,
            "compression_level": compression_level,
            "hailo_sdk_client": module_version("hailo_sdk_client"),
        }

        runner = ClientRunner(hw_arch=self.hw_arch)

        # ---- stage 1: parse ----
        # The input shape is pinned explicitly. The graph is already static at batch 1, but
        # stating it means a mismatch fails here with a clear message rather than surfacing as
        # a confusing allocation error during compilation.
        try:
            runner.translate_onnx_model(
                str(source), ctx.model,
                net_input_shapes={"input": [1, 3, ctx.resolution, ctx.resolution]},
                start_node_names = ['input'],
                # SqueezeNet's last Flatten Layer fails the phase,
                # End the graph at last GlobalAveragePool layer instead,
                # and move the remaininng Flatten computation to the host (CPU post processing)
                end_node_names = ['output'] if 'squeezenet' not in ctx.model else ["/classifier/classifier.3/GlobalAveragePool"],
            )
        except Exception as exc:
            raise ExportError(f"[parse] {type(exc).__name__}: {exc}") from exc
        
        parsed_har = ctx.work_path(f"{ctx.model}.har")
        runner.save_har(str(parsed_har))

        # ---- stage 2: optimize ----
        # The compiler expects channels-last float images. No normalisation layer is declared
        # in the model script, so the images must arrive already normalised exactly as in
        # training.
        calib = to_nhwc_float(ctx.calibration)

        # optimization_level is the main dial: 0 is plain min/max, 1 adds equalisation and is
        # the vendor default, and higher levels add bias correction and fine-tuning at the cost
        # of compile time. The default is kept because tuning it per model is exactly the
        # per-architecture adjustment the common track rules out.
        script_lines = [f"model_optimization_flavor(optimization_level={optimization_level}, compression_level={compression_level})"]
        extra = ctx.option("alls")
        if extra:
            script_lines += Path(extra).read_text().splitlines()
        runner.load_model_script("\n".join(script_lines) + "\n")

        try:
            runner.optimize(calib)
        except Exception as exc:
            raise ExportError(f"[optimize] {type(exc).__name__}: {exc}") from exc

        # The quantised archive is kept regardless of the intermediate setting: it is what you
        # reopen to inspect per-layer signal-to-noise if a model's accuracy disappoints.
        quantised_har = ctx.out_dir / f"{ctx.model}_quantized.har"
        runner.save_har(str(quantised_har))
        row["quantized_har_mb"] = round(quantised_har.stat().st_size / 2 ** 20, 3)
        row["quantized_har"] = str(ctx.paths.relative(quantised_har))

        # ---- stage 3: compile ----
        try:
            hef = runner.compile()
        except Exception as exc:
            raise ExportError(f"[compile] {type(exc).__name__}: {exc}") from exc
        out_path.write_bytes(hef)

        # ---- introspection ----
        # The context count explains an otherwise inexplicable latency result: a multi-context
        # model reloads weights between contexts on every inference.
        if have_command("hailortcli"):
            result = run_logged(["hailortcli", "parse-hef", str(out_path)],
                                ctx.log_path("hef_info"), timeout=120)
            if result.ok:
                row["hef_info_log"] = str(ctx.paths.relative(result.log_path))
                match = re.search(r"Number of contexts:\s*(\d+)", result.output, re.IGNORECASE)
                if match:
                    contexts = int(match.group(1))
                    row["hef_contexts"] = contexts
                    if contexts > 1:
                        row["warning"] = (
                            f"the binary uses {contexts} contexts; the device swaps weights "
                            f"between them, which carries a latency penalty")
        return row