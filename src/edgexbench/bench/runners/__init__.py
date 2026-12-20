"""
FILENAME:       src/edgexbench/bench/runners/__init__.py
DESCRIPTION:    Runner registry and artefact discovery.

                Keeps the mapping from platform name to runner class, and finds each platform's
                compiled artefacts in the layout the exporter wrote them to. Model names are
                recovered by stripping the platform's artefact suffix, so a benchmark row joins
                to an export row on the model name without anything having to be configured.

                Importing this module imports no vendor runtime. Each runner imports its own
                inside load(), so a machine with only the Edge TPU installed can still list what
                the Jetson would run.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-20
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from edgexbench.bench.runner import Runner
from edgexbench.bench.runners.cpu import CPURunner
from edgexbench.bench.runners.hailo import HailoRunner
from edgexbench.bench.runners.jetson import JetsonRunner
from edgexbench.bench.runners.tpu import EdgeTPURunner

# Platform -> runner class. Keys match the export target names so that one platform argument
# selects both the artefacts and the runner.
RUNNERS: dict[str, type[Runner]] = {
    "jetson": JetsonRunner,
    "tpu": EdgeTPURunner,
    "hailo": HailoRunner,
    "cpu": CPURunner,
}

# Platform -> artefact suffixes, most specific first. The first suffix a file matches is the one
# stripped to recover the model name, so "_int8.engine" must be tried before ".engine" or every
# Jetson model would be named "<model>_int8".
ARTIFACT_SUFFIXES: dict[str, tuple[str, ...]] = {
    "jetson": ("_int8.engine", "_fp16.engine", "_fp32.engine", ".engine"),
    "tpu": ("_edgetpu.tflite", ".tflite"),
    "hailo": (".hef",),
    "cpu": ("_int8.tflite", ".tflite", ".onnx"),
}


def make_runner(platform: str, artifact: Path, **kwargs: Any) -> Runner:
    """Construct the runner for a platform.

    Args:
        platform: Platform name, matching an export target.
        artifact: Path of the compiled artefact.
        **kwargs: Passed through to the runner, e.g. threads for the CPU runner.

    Returns:
        An unloaded runner.

    Raises:
        KeyError: If the platform has no registered runner.
    """
    try:
        cls = RUNNERS[platform]
    except KeyError as exc:
        raise KeyError(f"no runner for platform {platform!r}; known: "
                       f"{sorted(RUNNERS)}") from exc
    return cls(artifact, **kwargs)


def model_name_for(platform: str, artifact: Path) -> str:
    """Recover the model name from an artefact filename.

    Args:
        platform: Platform name.
        artifact: Path of the artefact.

    Returns:
        The model name, with the platform's artefact suffix removed.

    Raises:
        None.
    """
    filename = artifact.name
    for suffix in ARTIFACT_SUFFIXES.get(platform, ()):
        if filename.endswith(suffix):
            return filename[: -len(suffix)]
    return artifact.stem


def discover_artifacts(binaries_root: Path, platform: str, task: str,
                       only: list[str] | None = None) -> dict[str, Path]:
    """Find every compiled artefact for one platform.

    Args:
        binaries_root: Root the exporter wrote to, e.g. binaries/.
        platform: Platform name.
        task: Task name, e.g. "classification".
        only: Restrict to these model names; None takes everything found.

    Returns:
        Mapping of model name to artefact path, sorted by model name.

    Raises:
        FileNotFoundError: If the platform's artefact directory does not exist. An empty
            directory is not an error — nothing was built yet — but a missing one usually means
            the artefacts were never copied to this machine.
    """
    directory = binaries_root / platform / task
    if not directory.is_dir():
        raise FileNotFoundError(
            f"{directory} does not exist. Artefacts are built on the device that runs them; "
            f"copy this platform's directory across before benchmarking.")

    suffixes = ARTIFACT_SUFFIXES.get(platform, ())
    found: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or not any(path.name.endswith(s) for s in suffixes):
            continue
        name = model_name_for(platform, path)
        # A platform may hold several precisions of one model. Keep the first suffix in
        # preference order rather than whichever sorted last.
        if name not in found:
            found[name] = path

    if only:
        wanted = set(only)
        missing = wanted - set(found)
        if missing:
            raise FileNotFoundError(f"no artefact in {directory} for: {sorted(missing)}")
        found = {name: path for name, path in found.items() if name in wanted}

    return dict(sorted(found.items()))


def build_runners(binaries_root: Path, platform: str, task: str,
                  only: list[str] | None = None,
                  configure: Callable[[str, Path], dict[str, Any]] | None = None,
                  ) -> dict[str, Runner]:
    """Construct one unloaded runner per discovered artefact.

    Args:
        binaries_root: Root the exporter wrote to.
        platform: Platform name.
        task: Task name.
        only: Restrict to these model names.
        configure: Called with (model, artefact) to supply per-model runner arguments, which is
            how per-model postprocessing specs reach the runner — the Hailo SqueezeNets need a
            host-side flatten that no other model on that platform needs.

    Returns:
        Mapping of model name to unloaded runner.

    Raises:
        FileNotFoundError: Propagated from discover_artifacts.
        KeyError: Propagated from make_runner.
    """
    artifacts = discover_artifacts(binaries_root, platform, task, only)
    return {name: make_runner(platform, path, **(configure(name, path) if configure else {}))
            for name, path in artifacts.items()}