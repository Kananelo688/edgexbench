"""
FILENAME:       tools/groupscan.py
DESCRIPTION:    Report convolution group counts and operator versions for TFLite models.
                A TFLite CONV_2D filter has shape [out_channels, kh, kw, in_channels / groups],
                so dividing the input tensor's channel count by that last dimension recovers the
                group count. Group count is the sole determinant of whether the converter emits
                CONV_2D operator version 6, which the Edge TPU compiler's embedded TFLite 2.5
                parser cannot register.
                The model is parsed as a FlatBuffer rather than loaded into an interpreter.
                Allocating an interpreter runs the XNNPACK delegate, which refuses some graphs
                outright and would make a static question about shapes depend on whether a CPU
                kernel happens to accept the model.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-16
"""

from __future__ import annotations
import collections
import os
import sys
from typing import Any

#: Builtin operator codes needed here, from the TFLite schema. Hard-coded so the tool has no
#: dependency beyond the standard library when the flatbuffer path is available.
CONV_2D: int = 3
DEPTHWISE_CONV_2D: int = 4


def classify(in_channels: int, filter_in: int) -> str:
    """Name the convolution kind implied by a filter's input-channel dimension.

    Args:
        in_channels: Channel count of the convolution's input tensor.
        filter_in: Last dimension of the filter tensor, i.e. in_channels / groups.

    Returns:
        A human-readable classification.
    """
    if not filter_in:
        return "degenerate"
    groups = in_channels // filter_in
    if groups == 1:
        return "plain"
    # A depthwise convolution emitted as CONV_2D rather than DEPTHWISE_CONV_2D is a converter
    # artefact: the architecture asked for depthwise, which has its own well-supported operator.
    if groups == in_channels:
        return "DEPTHWISE-as-CONV_2D"
    return f"GROUPED g={groups}"


def read_flatbuffer(path: str) -> tuple[list[tuple[str, int]], list[tuple[int, int]]] | None:
    """Parse a TFLite model's operator codes and convolution shapes without an interpreter.

    Args:
        path: Path to a .tflite file.

    Returns:
        A list of (operator name, version) pairs and a list of (in_channels, filter_in) pairs
        for every CONV_2D, or None when the tflite package is not installed.
    """
    try:
        from tflite.Model import Model
        from tflite.BuiltinOperator import BuiltinOperator
    except ImportError:
        return None

    names = {v: k for k, v in vars(BuiltinOperator).items() if isinstance(v, int)}
    model = Model.GetRootAsModel(bytearray(open(path, "rb").read()), 0)

    codes: list[tuple[str, int]] = []
    raw: list[int] = []
    for i in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(i)
        code = oc.BuiltinCode() or oc.DeprecatedBuiltinCode()
        raw.append(code)
        codes.append((str(names.get(code, code)), oc.Version()))

    convs: list[tuple[int, int]] = []
    for s in range(model.SubgraphsLength()):
        sub = model.Subgraphs(s)
        for o in range(sub.OperatorsLength()):
            op = sub.Operators(o)
            if raw[op.OpcodeIndex()] != CONV_2D:
                continue
            ins = op.InputsAsNumpy()
            if len(ins) < 2:
                continue
            x = sub.Tensors(int(ins[0])).ShapeAsNumpy()
            w = sub.Tensors(int(ins[1])).ShapeAsNumpy()
            if len(x) != 4 or len(w) != 4:
                continue
            convs.append((int(x[3]), int(w[3])))
    return codes, convs


def read_interpreter(path: str) -> tuple[list[tuple[str, int]], list[tuple[int, int]]]:
    """Parse convolution shapes via the TFLite interpreter, with delegates disabled.

    Fallback for hosts without the tflite package. Default delegates are suppressed because
    XNNPACK refuses to prepare some valid graphs, which would abort a read-only inspection.

    Args:
        path: Path to a .tflite file.

    Returns:
        An empty operator-version list, since the interpreter does not expose versions, and a
        list of (in_channels, filter_in) pairs for every CONV_2D.

    Raises:
        RuntimeError: If the model cannot be loaded at all.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(
        model_path=path,
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES))
    interpreter.allocate_tensors()
    tensors = {d["index"]: d for d in interpreter.get_tensor_details()}

    convs: list[tuple[int, int]] = []
    for op in interpreter._get_ops_details():
        if op["op_name"] != "CONV_2D":
            continue
        ins = list(op["inputs"])
        if len(ins) < 2:
            continue
        x, w = tensors.get(ins[0]), tensors.get(ins[1])
        if x is None or w is None or len(x["shape"]) != 4 or len(w["shape"]) != 4:
            continue
        convs.append((int(x["shape"][3]), int(w["shape"][3])))
    return [], convs


def scan(path: str) -> None:
    """Print an operator-version table and CONV_2D group census for one model.

    Args:
        path: Path to a .tflite file.

    Returns:
        None.
    """
    print(f"\n=== {os.path.basename(path)} ===")
    try:
        parsed = read_flatbuffer(path)
        how = "flatbuffer"
        if parsed is None:
            parsed = read_interpreter(path)
            how = "interpreter (no delegates); pip install tflite for operator versions"
        codes, convs = parsed
    except Exception as exc:
        print(f"  unreadable: {type(exc).__name__}: {exc}")
        return

    if codes:
        # Any version the Edge TPU compiler's TFLite 2.5 parser predates is flagged, since an
        # unregistrable operator stops the model being read at all.
        print("  operator codes:")
        for name, version in sorted(codes):
            flag = "   <-- rejected by edgetpu_compiler" if (
                name == "CONV_2D" and version >= 6) else ""
            print(f"    {name:24s} v{version}{flag}")

    buckets: collections.Counter = collections.Counter()
    examples: dict[str, str] = {}
    for in_channels, filter_in in convs:
        kind = classify(in_channels, filter_in)
        buckets[kind] += 1
        examples.setdefault(kind, f"in_ch={in_channels} filter_in={filter_in}")

    print("  CONV_2D census:")
    if not buckets:
        print("    none")
    for kind, count in buckets.most_common():
        print(f"    {count:4d}  {kind:24s}  e.g. {examples[kind]}")
    print(f"  [read via {how}]")


def main() -> int:
    """Scan every model named on the command line.

    Returns:
        0 on success, 2 when no arguments were given.
    """
    if len(sys.argv) < 2:
        print("usage: python groupscan.py MODEL.tflite [MODEL.tflite ...]")
        return 2
    for path in sys.argv[1:]:
        scan(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())