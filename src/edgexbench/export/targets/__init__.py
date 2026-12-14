"""
FILENAME:       src/edgexbench/export/targets/__init__.py
DESCRIPTION:    Registry of export targets. Target modules are imported lazily so that a run for
                one backend never pays for, nor fails on, another backend's dependencies: the
                Hailo compiler and TensorFlow cannot usually coexist in one environment, and
                TensorRT exists only on the Jetson.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-14
"""

from __future__ import annotations

from typing import Any, Callable

from edgexbench.export.base import ExportTarget

# Target identifier -> (module path, factory name). The module is imported only when the
# target is requested.
_REGISTRY: dict[str, tuple[str, str]] = {
    "tpu": ("edgexbench.export.targets.tpu", "TpuTarget"),
    "hailo": ("edgexbench.export.targets.hailo", "HailoTarget"),
    "jetson": ("edgexbench.export.targets.jetson", "JetsonTarget"),
    "cpu": ("edgexbench.export.targets.cpu", "CpuTarget"),
}

# Alternative spellings accepted on the command line, so the identifier used in a paper or a
# shell history need not match the internal name exactly.
_ALIASES: dict[str, str] = {
    "coral": "tpu",
    "edgetpu": "tpu",
    "edge-tpu": "tpu",
    "hailo8l": "hailo",
    "hailo-8l": "hailo",
    "rpi": "cpu",
    "rpi-cpu": "cpu",
    "pi": "cpu",
    "trt": "jetson",
    "tensorrt": "jetson",
    "orin": "jetson",
}

# One-line descriptions, available without importing the target modules.
DESCRIPTIONS: dict[str, str] = {
    "tpu": "Coral Edge TPU — onnx2tf, full-integer TFLite, edgetpu_compiler (x86_64 Linux)",
    "hailo": "Hailo-8L — Dataflow Compiler parse/optimize/compile to HEF (x86_64 Linux)",
    "jetson": "Jetson Orin Nano — TensorRT engine (must be built on the device)",
    "cpu": "Raspberry Pi 5 CPU — statically quantised INT8 ONNX (portable)",
}


def available_targets() -> list[str]:
    """List the registered target identifiers.

    Returns:
        Sorted target names.
    """
    return sorted(_REGISTRY)


def all_names() -> list[str]:
    """List every identifier accepted on the command line, including aliases.

    Returns:
        Sorted names and aliases.
    """
    return sorted(set(_REGISTRY) | set(_ALIASES))


def resolve_name(name: str) -> str:
    """Normalise a command-line target identifier.

    Args:
        name: Identifier or alias.

    Returns:
        The canonical target identifier.

    Raises:
        KeyError: If the identifier is unknown.
    """
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _REGISTRY:
        raise KeyError(f"unknown target {name!r}; available: {available_targets()}")
    return key


def get_target(name: str, **kwargs: Any) -> ExportTarget:
    """Construct one export target.

    Args:
        name: Identifier or alias.
        **kwargs: Constructor arguments for the target, such as the Jetson precision.

    Returns:
        The constructed target.

    Raises:
        KeyError: If the identifier is unknown.
        ImportError: If the target module cannot be imported.
    """
    import importlib

    key = resolve_name(name)
    module_path, factory_name = _REGISTRY[key]
    module = importlib.import_module(module_path)
    factory: Callable[..., ExportTarget] = getattr(module, factory_name)
    return factory(**kwargs)