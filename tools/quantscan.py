"""
FILENAME:       tools/quantscan.py
DESCRIPTION:    Report per-tensor quantisation scales for INT8 TFLite models.
                A tensor's scale is the real-world size of one integer step, so an extreme scale
                means the tensor's value range was stretched far beyond its useful activations.
                Controlled probes show the Edge TPU compiler aborting without any diagnostic on
                graphs containing such a tensor: a PADV2 constant producing a scale of 39.2 fails
                where the same graph at 3.9 compiles. This tool measures that property directly
                from a model file, so a silent compile failure can be predicted rather than
                merely observed.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-16
"""

from __future__ import annotations
import os
import sys

#: Scales above this were observed to compile; see the calibration table in the project notes.
KNOWN_GOOD_SCALE: float = 3.93
#: The lowest scale observed to trigger a silent compiler abort.
KNOWN_BAD_SCALE: float = 39.23


def tensor_scales(path: str) -> list[tuple[float, str, list[int]]]:
    """Collect every quantised tensor's largest scale factor.

    Per-channel quantisation gives a tensor one scale per output channel; the largest is taken,
    since a single out-of-range channel is enough to distort the tensor's representation.

    Args:
        path: Path to a .tflite file.

    Returns:
        A list of (scale, tensor name, shape) tuples, unsorted.

    Raises:
        ImportError: If the tflite package is not installed.
    """
    from tflite.Model import Model

    model = Model.GetRootAsModel(bytearray(open(path, "rb").read()), 0)
    found: list[tuple[float, str, list[int]]] = []
    for s in range(model.SubgraphsLength()):
        sub = model.Subgraphs(s)
        for t in range(sub.TensorsLength()):
            tensor = sub.Tensors(t)
            quant = tensor.Quantization()
            if quant is None:
                continue
            scales = quant.ScaleAsNumpy()
            if not hasattr(scales, "__len__") or len(scales) == 0:
                continue
            name = (tensor.Name() or b"").decode("utf8", "replace")
            shape = [int(v) for v in tensor.ShapeAsNumpy()]
            found.append((float(max(scales)), name, shape))
    return found


def verdict(max_scale: float) -> str:
    """Classify a model by its largest quantisation scale.

    Args:
        max_scale: The model's largest per-tensor scale.

    Returns:
        A short verdict string.
    """
    if max_scale >= KNOWN_BAD_SCALE:
        return "AT OR ABOVE a scale observed to fail"
    if max_scale > KNOWN_GOOD_SCALE:
        return "between the highest passing and lowest failing probe"
    return "within the range observed to compile"


def scan(path: str, top: int = 3) -> None:
    """Print the quantisation-scale profile of one model.

    Args:
        path: Path to a .tflite file.
        top: How many of the largest-scaled tensors to list.

    Returns:
        None.
    """
    try:
        found = tensor_scales(path)
    except Exception as exc:
        print(f"{os.path.basename(path):34s} unreadable: {type(exc).__name__}: {exc}")
        return
    if not found:
        print(f"{os.path.basename(path):34s} no quantised tensors")
        return

    found.sort(key=lambda r: r[0], reverse=True)
    scales = sorted(r[0] for r in found)
    median = scales[len(scales) // 2]
    worst = found[0][0]
    over_one = sum(1 for v in scales if v > 1.0)

    print(f"\n{os.path.basename(path)}")
    print(f"  max_scale={worst:12.5f}  median={median:9.5f}  "
          f"tensors={len(scales)}  scale>1.0: {over_one}")
    print(f"  {verdict(worst)}")
    for scale, name, shape in found[:top]:
        print(f"    {scale:12.5f}  {name[:60]}  shape={shape}")


def main() -> int:
    """Scan every model named on the command line.

    Returns:
        0 on success, 2 when no arguments were given.
    """
    if len(sys.argv) < 2:
        print("usage: python quantscan.py MODEL.tflite [MODEL.tflite ...]")
        return 2
    for path in sys.argv[1:]:
        scan(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())