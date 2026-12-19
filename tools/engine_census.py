#!/usr/bin/env python3
"""
FILENAME:     engine_census.py
DESCRIPTION:  Measures the precision composition of built TensorRT engines.
              Reads each engine's inspector layer information, classifies every
              compute layer by the datatype of its input tensors, and reports
              the fraction that genuinely executes in INT8. Optionally writes
              the measurement back into the export ledger.

              The INT8 builder flag is permission, not instruction: TensorRT may
              select a higher-precision kernel whenever it measures one faster,
              and an engine that builds with the flag set is therefore no
              evidence that anything runs in INT8. This tool supplies the
              measurement that the flag does not.
AUTHOR:       Kananelo Chabeli
DATE-CREATED: 2026-12-19
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

# NOTE: stdlib only, by design. This runs on the Jetson, where the venv layers
# over dpkg-managed packages and any C extension from dist-packages is compiled
# against JetPack's numpy. A pandas import here would reintroduce exactly the
# ABI break that cost a full sweep. The ledger is a flat table of scalars; csv
# is sufficient and cannot fail that way.

# NOTE: deliberately standalone — it imports nothing from edgexbench. A reviewer
# reproducing this work can point it at any .engine file without installing or
# running the export pipeline, which is the point of an independent instrument.

# TensorRT reports precision only as prose inside each tensor's
# "Format/Datatype" field, e.g. "Four wide channel vectorized row major Int8
# format" or "Row major linear FP32". There is no top-level precision key.
_DATATYPE_TOKEN = re.compile(
    r"(?<![A-Za-z])(UInt8|Int8|Int32|Int64|FP32|FP16|FP8|BF16|Bool|Float|Half)(?![A-Za-z])"
)

# Spellings that differ between TensorRT releases but mean the same width.
_NORMALISE = {"HALF": "FP16", "FLOAT": "FP32"}

# Reformat nodes are format conversions inserted at precision boundaries, not
# computation. Counting them in the denominator would make an engine look less
# INT8 the more aggressively it used INT8, so they are tallied separately. Their
# count is reported because it is informative in its own right: many reformats
# relative to compute layers means the engine is thrashing between precisions.
_REFORMAT_TYPES = frozenset({"Reformat"})

_UNKNOWN = "UNKNOWN"

# Suffixes appended to the model name when an artefact is written, stripped to
# recover the key used in the ledger's `model` column.
_DEFAULT_PRECISION_SUFFIXES = ("_int8", "_fp16", "_fp32", "_best")

# Columns this tool owns. Any of these already present in the ledger are
# overwritten; everything else in the ledger is preserved untouched.
CENSUS_FIELDS = (
    "engine_layers",
    "compute_layers",
    "reformat_layers",
    "int8_layers",
    "int8_layer_frac",
    "fp16_layers",
    "fp32_layers",
    "mixed_layers",
    "unknown_layers",
    "precision_mix",
    "census_schema",
    "census_error",
)


def _import_tensorrt() -> Any:
    """Import the TensorRT Python bindings.

    Deferred so that --help and argument errors work on a machine without
    TensorRT installed, which is most machines that will read this repository.

    SAFETY: this raises rather than exiting. A library function that calls
    sys.exit raises SystemExit, which derives from BaseException and so passes
    straight through the `except Exception` guards that are meant to turn one
    unreadable engine into one recorded error. Translating the failure into a
    message belongs to main(), not here.

    Args:
        None.

    Returns:
        The imported `tensorrt` module.

    Raises:
        ImportError: If the bindings are not importable, with a message naming
            the usual cause on JetPack (a venv created without
            --system-site-packages cannot see /usr/lib/python3/dist-packages).
    """
    try:
        import tensorrt  # noqa: PLC0415 - deliberately deferred
    except ImportError as exc:
        raise ImportError(
            f"tensorrt is not importable: {exc}. On JetPack the bindings are "
            "installed by dpkg into /usr/lib/python3/dist-packages and are "
            "invisible to a venv created without --system-site-packages."
        ) from exc
    return tensorrt


def tensor_datatype(descriptor: str) -> str:
    """Extract the datatype from a tensor's Format/Datatype description.

    Args:
        descriptor: The prose format string TensorRT emits, for example
            "Thirty-two wide channel vectorized row major Int8 format".

    Returns:
        A normalised datatype name such as "INT8", "FP16" or "FP32", or
        "UNKNOWN" when no recognised token is present.

    Raises:
        None.
    """
    match = _DATATYPE_TOKEN.search(descriptor or "")
    if match is None:
        return _UNKNOWN
    token = match.group(1).upper()
    return _NORMALISE.get(token, token)


def layer_input_datatypes(layer: dict) -> list[str]:
    """Collect the datatypes of a layer's input tensors.

    Classification uses inputs rather than outputs because the input format
    determines which kernel runs: a convolution fed INT8 activations executes an
    IMMA or DP4A kernel regardless of the datatype it emits. Classifying on
    output would misreport every INT8 convolution that writes FP32 into a
    higher-precision successor.

    Args:
        layer: One layer object from the engine inspector's JSON output.

    Returns:
        A list of normalised datatype names, one per input tensor, empty when
        the layer declares no inputs.

    Raises:
        None.
    """
    return [
        tensor_datatype(tensor.get("Format/Datatype", ""))
        for tensor in (layer.get("Inputs") or [])
        if isinstance(tensor, dict)
    ]


def classify_layer(layer: dict) -> str:
    """Assign a single precision label to one compute layer.

    Args:
        layer: One layer object from the engine inspector's JSON output.

    Returns:
        One of "INT8", "FP16", "FP32", another single datatype name,
        "MIXED(a/b)" when inputs disagree, "NO_INPUTS", or "UNKNOWN" when no
        input datatype could be parsed.

    Raises:
        None.
    """
    datatypes = layer_input_datatypes(layer)
    if not datatypes:
        return "NO_INPUTS"

    distinct = sorted(set(datatypes))

    # An unparseable format string is reported as such rather than folded into a
    # precision bucket. Silently bucketing the unknown is the defect this tool
    # exists to prevent: a parser that did so reported 0% INT8 across sixteen
    # engines, nine of which were in fact above 0.94.
    if all(name == _UNKNOWN for name in distinct):
        return _UNKNOWN
    if len(distinct) == 1:
        return distinct[0]
    return "MIXED(" + "/".join(distinct) + ")"


def read_layer_information(path: Path) -> list:
    """Deserialise an engine and return its inspector layer list.

    The detail available here is fixed at build time by the builder's
    ProfilingVerbosity. If the engine was built at the default
    kLAYER_NAMES_ONLY, the inspector yields bare name strings and no precision
    can be recovered without rebuilding.

    Args:
        path: Filesystem path to a serialised TensorRT engine.

    Returns:
        The list of layer entries, each normally a dict.

    Raises:
        RuntimeError: If the engine cannot be deserialised, or the inspector
            output is not valid JSON.
    """
    trt = _import_tensorrt()

    logger = trt.Logger(trt.Logger.ERROR)
    # Engines containing plugin layers will not deserialise without this.
    trt.init_libnvinfer_plugins(logger, "")

    runtime = trt.Runtime(logger)
    with open(path, "rb") as handle:
        engine = runtime.deserialize_cuda_engine(handle.read())
    if engine is None:
        raise RuntimeError(
            "deserialize_cuda_engine returned None; the engine was most likely "
            "built for a different GPU architecture, TensorRT or CUDA version"
        )

    inspector = engine.create_engine_inspector()
    raw = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"inspector output is not JSON: {exc}") from exc

    # The payload has been a dict with a "Layers" key in the releases tested;
    # NVIDIA document that further keys may be added, so a bare list is accepted
    # rather than assumed away.
    if isinstance(payload, dict):
        return payload.get("Layers", [])
    return payload if isinstance(payload, list) else []


def census_engine(path: Path) -> dict:
    """Measure the precision composition of one engine.

    Args:
        path: Filesystem path to a serialised TensorRT engine.

    Returns:
        A dict of the CENSUS_FIELDS columns. On failure every measurement field
        is empty and `census_error` carries the reason, so a single unreadable
        engine never aborts a sweep.

    Raises:
        None.
    """
    blank = {field: "" for field in CENSUS_FIELDS}

    try:
        layers = read_layer_information(path)
    except Exception as exc:  # noqa: BLE001 - one bad engine must not stop the rest
        blank["census_error"] = f"{type(exc).__name__}: {exc}"[:300]
        return blank

    buckets: Counter[str] = Counter()
    reformat = 0
    unparsed_tensors = 0
    total_tensors = 0

    for layer in layers:
        # kLAYER_NAMES_ONLY engines yield strings here; there is nothing to
        # measure and saying so is the only honest outcome.
        if not isinstance(layer, dict):
            blank["census_error"] = (
                "engine holds layer names only; rebuild with "
                "ProfilingVerbosity.DETAILED to make precision observable"
            )
            blank["engine_layers"] = len(layers)
            blank["census_schema"] = "names-only"
            return blank

        if layer.get("LayerType") in _REFORMAT_TYPES:
            reformat += 1
            continue

        datatypes = layer_input_datatypes(layer)
        total_tensors += len(datatypes)
        unparsed_tensors += sum(1 for name in datatypes if name == _UNKNOWN)
        buckets[classify_layer(layer)] += 1

    compute = sum(buckets.values())
    int8 = buckets.get("INT8", 0)
    mixed = sum(count for label, count in buckets.items() if label.startswith("MIXED"))

    # A schema the parser cannot read must be visible in the ledger, not
    # rendered as a plausible-looking zero.
    if unparsed_tensors:
        schema = f"degraded:{unparsed_tensors}/{total_tensors} tensors unparsed"
    else:
        schema = "ok"

    return {
        "engine_layers": compute + reformat,
        "compute_layers": compute,
        "reformat_layers": reformat,
        "int8_layers": int8,
        "int8_layer_frac": round(int8 / compute, 4) if compute else "",
        "fp16_layers": buckets.get("FP16", 0),
        "fp32_layers": buckets.get("FP32", 0),
        "mixed_layers": mixed,
        "unknown_layers": buckets.get(_UNKNOWN, 0),
        "precision_mix": "; ".join(f"{k}={v}" for k, v in buckets.most_common()),
        "census_schema": schema,
        "census_error": "",
    }


def model_name_from_path(path: Path, suffixes: Iterable[str]) -> str:
    """Recover the ledger's model key from an engine filename.

    Args:
        path: Path to an engine, for example `mobilenetv2_100_int8.engine`.
        suffixes: Precision suffixes to strip, longest match applied.

    Returns:
        The model name, for example `mobilenetv2_100`.

    Raises:
        None.
    """
    stem = path.stem
    for suffix in sorted(suffixes, key=len, reverse=True):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def write_ledger(ledger: Path, measurements: dict[str, dict], key: str) -> tuple[int, list[str]]:
    """Merge census columns into an existing export ledger.

    Args:
        ledger: Path to the CSV written by the export pipeline.
        measurements: Census results keyed by model name.
        key: Name of the ledger column holding the model name.

    Returns:
        A tuple of the number of rows updated and the list of model names that
        had an engine but no matching ledger row.

    Raises:
        FileNotFoundError: If the ledger does not exist.
        KeyError: If the ledger has no column named `key`.
    """
    if not ledger.exists():
        raise FileNotFoundError(ledger)

    with open(ledger, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if key not in fieldnames:
        raise KeyError(f"ledger has no '{key}' column; columns are {fieldnames}")

    for field in CENSUS_FIELDS:
        if field not in fieldnames:
            fieldnames.append(field)

    updated = 0
    seen: set[str] = set()
    for row in rows:
        name = row.get(key, "")
        if name in measurements:
            row.update(measurements[name])
            seen.add(name)
            updated += 1
        # DictWriter requires every key present on every row.
        for field in fieldnames:
            row.setdefault(field, "")

    # SAFETY: keep one pristine copy of the pipeline's own output, and swap the
    # new file in atomically so an interrupted write cannot leave a half-written
    # ledger where the complete one used to be.
    backup = ledger.with_suffix(ledger.suffix + ".bak")
    if not backup.exists():
        backup.write_bytes(ledger.read_bytes())

    temporary = ledger.with_suffix(ledger.suffix + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, ledger)

    return updated, sorted(set(measurements) - seen)


def dump_layers(path: Path, non_int8_only: bool) -> None:
    """Print per-layer precision detail for one engine.

    Replaces the ad-hoc scripts otherwise needed to ask why a particular
    architecture declined INT8; `Metadata` names the ONNX ops a layer came from.

    Args:
        path: Filesystem path to a serialised TensorRT engine.
        non_int8_only: Restrict output to layers not classified INT8.

    Returns:
        None.

    Raises:
        RuntimeError: Propagated from read_layer_information.
    """
    layers = read_layer_information(path)
    types: Counter[tuple[str, str]] = Counter()

    for layer in layers:
        if not isinstance(layer, dict) or layer.get("LayerType") in _REFORMAT_TYPES:
            continue
        label = classify_layer(layer)
        if non_int8_only and label == "INT8":
            continue
        types[(str(layer.get("LayerType")), label)] += 1
        print(
            f"{str(layer.get('LayerType')):<20} {label:<14} "
            f"{str(layer.get('Metadata', ''))[:70]}"
        )

    print("\n--- layer types ---")
    for (layer_type, label), count in types.most_common():
        print(f"{count:>5}  {layer_type:<22} {label}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build and parse the command line.

    Args:
        argv: Argument vector, defaulting to sys.argv[1:].

    Returns:
        The parsed namespace.

    Raises:
        SystemExit: On argument error, via argparse.
    """
    parser = argparse.ArgumentParser(
        description="Measure the real precision composition of TensorRT engines.",
        epilog="Exit status: 0 measured, 1 nothing to measure, 2 schema degraded.",
    )
    parser.add_argument(
        "engines",
        nargs="*",
        default=["binaries/jetson/classification/*.engine"],
        help="engine files or globs (default: binaries/jetson/classification/*.engine)",
    )
    parser.add_argument(
        "--write-ledger",
        metavar="CSV",
        help="merge the census columns into this export ledger",
    )
    parser.add_argument(
        "--model-column",
        default="model",
        help="ledger column holding the model name (default: model)",
    )
    parser.add_argument(
        "--per-layer",
        metavar="ENGINE",
        help="print per-layer detail for one engine instead of a summary",
    )
    parser.add_argument(
        "--non-int8-only",
        action="store_true",
        help="with --per-layer, show only layers that are not INT8",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Argument vector, defaulting to sys.argv[1:].

    Returns:
        0 when every engine was measured cleanly, 1 when no engine was found,
        2 when at least one engine produced an unreadable or degraded schema.

    Raises:
        None.
    """
    args = parse_args(argv)

    # Checked once, up front: without the bindings every engine would report the
    # same error, which is noise rather than a measurement.
    try:
        _import_tensorrt()
    except ImportError as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.per_layer:
        dump_layers(Path(args.per_layer), args.non_int8_only)
        return 0

    paths: list[Path] = []
    for pattern in args.engines:
        candidate = Path(pattern)
        if candidate.is_file():
            paths.append(candidate)
        else:
            paths.extend(sorted(Path().glob(pattern)))
    paths = sorted(set(paths))

    if not paths:
        print(f"no engines matched {args.engines}", file=sys.stderr)
        return 1

    measurements = {model_name_from_path(p, _DEFAULT_PRECISION_SUFFIXES): census_engine(p)
                    for p in paths}

    if args.json:
        print(json.dumps(measurements, indent=2))
    else:
        print(f"{'model':<34}{'cmp':>5}{'int8':>6}{'frac':>7}{'rfmt':>6}  mix")
        for name in sorted(measurements):
            row = measurements[name]
            if row["census_error"]:
                print(f"{name:<34}  ERROR {row['census_error']}")
                continue
            frac = row["int8_layer_frac"]
            print(
                f"{name:<34}{row['compute_layers']:>5}{row['int8_layers']:>6}"
                f"{frac if frac == '' else format(frac, '.2f'):>7}"
                f"{row['reformat_layers']:>6}  {row['precision_mix']}"
            )

    degraded = {n: r for n, r in measurements.items()
                if r["census_error"] or r["census_schema"] not in ("ok", "")}
    for name, row in sorted(degraded.items()):
        print(f"  SCHEMA  {name}: {row['census_error'] or row['census_schema']}", file=sys.stderr)

    if args.write_ledger:
        updated, orphans = write_ledger(
            Path(args.write_ledger), measurements, args.model_column
        )
        print(f"\nledger: {updated} rows updated in {args.write_ledger}")
        if orphans:
            print(f"  engines with no ledger row: {', '.join(orphans)}", file=sys.stderr)

    return 2 if degraded else 0


if __name__ == "__main__":
    raise SystemExit(main())