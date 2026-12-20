"""
FILENAME:       src/edgexbench/bench/accuracy.py
DESCRIPTION:    Top-1 and top-5 accuracy over the ImageNet-100 validation split, measured
                through the same Runner objects that produce the latencies.

                Accuracy deliberately goes through Runner.predict() rather than calling the
                runtime directly. The quantisation, the dequantisation, the host-side flatten
                that the Hailo SqueezeNets need, the preprocessing that must match what the
                calibrator saw — all of it lives in the runner, and an accuracy measured on a
                different path would not describe the artefact whose latency sits beside it in
                the ledger.

                Accuracy keeps its own protocol record and its own ledger, separate from the
                latency ones. Warm-up and iteration counts do not apply to it, and the full
                validation split is not the small cycling pool used for timing, so sharing a
                protocol digest would make every latency run and every accuracy run report each
                other as incomparable. What matters here is which validation data was used and
                how much of it, and that is what this protocol hashes.

                Predictions are written out per model. Cross-platform agreement — how often two
                platforms give the same answer for the same image — is a stronger statement
                about transferability than two accuracy figures that happen to be close, and it
                cannot be recovered later from a scalar.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-20
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from edgexbench.bench.harness import ResultLedger, record_protocol
from edgexbench.bench.runner import (MeasurementProtocol, Runner, RunnerError,
                                     format_clashes, host_description, results_dir)
from edgexbench.bench.runners import RUNNERS, build_runners, discover_artifacts

# Kept apart from the latency protocol and ledger on purpose; see the module docstring.
ACCURACY_PROTOCOL_FILENAME: str = "accuracy_protocol.json"
ACCURACY_LEDGER_FILENAME: str = "accuracy_log.csv"
PREDICTIONS_DIRNAME: str = "predictions"

DEFAULT_BINARIES = Path("binaries")
DEFAULT_RESULTS = Path("results")
DEFAULT_VAL_CACHE = Path("dataset/ImageNet-100-Cache")

# A model whose top-1 is within this multiple of chance is almost certainly being scored against
# permuted labels rather than performing badly; see _sanity_warnings.
CHANCE_MULTIPLE: float = 2.0


class AccuracyError(RuntimeError):
    """Raised when accuracy cannot be measured under the stated protocol."""


# ---------------------------------------------------------------------------------------------
# Validation data
# ---------------------------------------------------------------------------------------------


def load_validation(cache: Path, images_path: Path | None = None,
                    labels_path: Path | None = None,
                    limit: int | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """Load the validation images and their labels from the npy cache.

    The cache is not tracked by git and is copied to each device before a run, so the arrays are
    identified by shape and dtype rather than by filename, and the pair is digested so that a
    device scored against a different copy is detectable.

    Args:
        cache: Directory holding the validation .npy files.
        images_path: Explicit path to the images array, bypassing the search.
        labels_path: Explicit path to the labels array, bypassing the search.
        limit: Score only the first N images. Changes the protocol digest, so a limited run is
            recorded as the different experiment it is.

    Returns:
        A tuple of (uint8 NHWC images, int64 labels, digest of the pair).

    Raises:
        FileNotFoundError: If either array cannot be located.
        AccuracyError: If the two arrays disagree on length.
    """
    images = labels = None

    if images_path is not None:
        images = np.load(images_path, mmap_mode="r")
    if labels_path is not None:
        labels = np.load(labels_path, mmap_mode="r")

    if images is None or labels is None:
        if not cache.is_dir():
            raise FileNotFoundError(
                f"{cache} does not exist. The validation cache is not tracked by git; copy it "
                f"to this device, or pass --val-images and --val-labels.")
        for path in sorted(cache.glob("*.npy")):
            try:
                array = np.load(path, mmap_mode="r")
            except (OSError, ValueError):
                continue
            if images is None and array.ndim == 4 and array.dtype == np.uint8:
                images = array
            elif labels is None and array.ndim == 1 and np.issubdtype(array.dtype, np.integer):
                labels = array

    if images is None:
        raise FileNotFoundError(f"no 4-D uint8 image array found in {cache}")
    if labels is None:
        raise FileNotFoundError(f"no 1-D integer label array found in {cache}")
    if len(images) != len(labels):
        raise AccuracyError(f"{len(images)} images but {len(labels)} labels; these are not a "
                            f"matched pair")

    if limit:
        images, labels = images[:limit], labels[:limit]

    images = np.ascontiguousarray(images)
    labels = np.ascontiguousarray(labels).astype(np.int64)

    digest = hashlib.sha256()
    digest.update(images.tobytes())
    digest.update(labels.tobytes())
    return images, labels, digest.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------


def topk_indices(logits: np.ndarray, k: int) -> np.ndarray:
    """Return the indices of the k highest logits per row, highest first.

    argpartition is used rather than a full sort because k is small and the class count is not;
    over a full validation split the difference is measurable and the result is identical.

    Args:
        logits: float array of shape (batch, classes).
        k: Number of top predictions to return.

    Returns:
        int array of shape (batch, min(k, classes)).

    Raises:
        None.
    """
    classes = logits.shape[-1]
    k = min(k, classes)
    partitioned = np.argpartition(-logits, kth=k - 1, axis=-1)[:, :k]
    ordering = np.argsort(-np.take_along_axis(logits, partitioned, axis=-1), axis=-1)
    return np.take_along_axis(partitioned, ordering, axis=-1)


def _batched(images: np.ndarray, labels: np.ndarray,
             batch_size: int) -> Iterator[tuple[np.ndarray, np.ndarray, int]]:
    """Yield validation batches, padding the final short one.

    The engines are built at a static batch, so a trailing partial batch cannot simply be fed
    through. It is padded by repeating its last image and the padding is trimmed from the
    predictions, which keeps every real image scored exactly once.

    Args:
        images: uint8 NHWC validation images.
        labels: Matching labels.
        batch_size: Images per inference.

    Returns:
        An iterator of (padded image batch, true labels for the real rows, number of real rows).

    Raises:
        None.
    """
    total = len(images)
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        real = stop - start
        batch = images[start:stop]
        if real < batch_size:
            padding = np.repeat(batch[-1:], batch_size - real, axis=0)
            batch = np.concatenate([batch, padding], axis=0)
        yield np.ascontiguousarray(batch), labels[start:stop], real


def evaluate_model(runner: Runner, images: np.ndarray, labels: np.ndarray,
                   batch_size: int = 1,
                   progress_every: int = 500) -> tuple[dict[str, Any], np.ndarray]:
    """Score one loaded model over the whole validation split.

    Args:
        runner: A loaded runner.
        images: uint8 NHWC validation images.
        labels: Matching labels.
        batch_size: Images per inference; clamped to the artefact's static batch when it has one.
        progress_every: Print a progress line this often; 0 silences it.

    Returns:
        A tuple of the accuracy columns and the top-5 prediction indices, shape (n, 5).

    Raises:
        RunnerError: Propagated from the runner.
    """
    # A static engine dictates the batch. Honouring the artefact rather than the flag avoids a
    # shape error several thousand images into a sweep.
    static = runner.info.input_shape[0] if runner.info.input_shape else 0
    if isinstance(static, int) and static > 0 and static != batch_size:
        batch_size = static

    top1 = top5 = seen = 0
    predictions = np.full((len(images), 5), -1, dtype=np.int32)

    for batch, truth, real in _batched(images, labels, batch_size):
        logits, _ = runner.predict(batch)
        logits = np.asarray(logits, dtype=np.float32).reshape(batch.shape[0], -1)[:real]
        best = topk_indices(logits, 5)

        predictions[seen:seen + real, :best.shape[1]] = best
        top1 += int((best[:, 0] == truth).sum())
        top5 += int((best == truth[:, None]).any(axis=1).sum())
        seen += real

        if progress_every and seen % progress_every < batch_size:
            print(f"      {seen}/{len(images)}  top1 {top1 / seen:.4f}", flush=True)

    classes = int(labels.max()) + 1
    return ({"n_eval": seen,
             "n_classes": classes,
             "top1_correct": top1,
             "top5_correct": top5,
             "top1": round(top1 / seen, 6) if seen else "",
             "top5": round(top5 / seen, 6) if seen else "",
             "eval_batch_size": batch_size},
            predictions)


def _sanity_warnings(row: dict[str, Any], baseline_top1: float | None) -> list[str]:
    """Flag accuracy figures that indicate a measurement fault rather than a model property.

    Two failures look like a bad model and are not. Accuracy at chance means the predictions are
    being scored against a different class ordering than the one the model was trained with —
    the cache's label order and the model's output order have diverged. A collapse against a
    known FP32 baseline means quantisation destroyed the model, which is a real finding only if
    the pipeline is otherwise sound and is worth stating loudly either way.

    Args:
        row: The accuracy columns for one model.
        baseline_top1: Reference FP32 top-1 for this model, when known.

    Returns:
        Warning lines, empty when nothing is suspicious.

    Raises:
        None.
    """
    warnings: list[str] = []
    top1 = row.get("top1")
    classes = row.get("n_classes") or 0
    if not isinstance(top1, float) or not classes:
        return warnings

    chance = 1.0 / classes
    if top1 <= CHANCE_MULTIPLE * chance:
        warnings.append(
            f"top-1 {top1:.4f} is at or near chance ({chance:.4f} for {classes} classes). This "
            f"is the signature of a label-ordering mismatch between the validation cache and "
            f"the model's output indices, NOT of a bad model. Check the class ordering before "
            f"recording this as a result.")

    if baseline_top1 is not None and baseline_top1 > 0:
        drop = baseline_top1 - top1
        if drop > 0.05:
            warnings.append(
                f"top-1 fell {drop:.4f} against the FP32 baseline ({baseline_top1:.4f} -> "
                f"{top1:.4f}). Verify the preprocessing matches what the calibrator saw before "
                f"attributing this to quantisation.")
    return warnings


# ---------------------------------------------------------------------------------------------
# Protocol, scoped to accuracy
# ---------------------------------------------------------------------------------------------


def accuracy_protocol(images: np.ndarray, digest: str, batch_size: int,
                      notes: str = "") -> MeasurementProtocol:
    """Build the protocol that identifies one accuracy experiment.

    Warm-up and iteration counts are fixed at zero because they are meaningless here; what
    distinguishes two accuracy runs is the validation data and how much of it was used.

    Args:
        images: The validation images about to be scored.
        digest: Digest of the image/label pair.
        batch_size: Requested batch size.
        notes: Free text, not part of the digest.

    Returns:
        The protocol.

    Raises:
        None.
    """
    return MeasurementProtocol(warmup=0, iterations=0, batch_size=batch_size,
                               input_height=int(images.shape[1]),
                               input_width=int(images.shape[2]),
                               val_digest=digest, val_n=int(images.shape[0]), notes=notes)


def check_accuracy_comparability(protocol: MeasurementProtocol,
                                 root: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Compare against every accuracy protocol already recorded in the results tree.

    Scans only ACCURACY_PROTOCOL_FILENAME, so latency protocols are untouched by this check and
    it by them.

    Args:
        protocol: The protocol about to be used.
        root: Root of the results tree.

    Returns:
        A list of (record path, differences), each difference as (this run, already recorded).

    Raises:
        None.
    """
    clashes: list[tuple[Path, dict[str, Any]]] = []
    if not root.exists():
        return clashes
    for path in sorted(root.rglob(ACCURACY_PROTOCOL_FILENAME)):
        try:
            other = MeasurementProtocol.load(path)
        except (OSError, ValueError):
            continue
        diff = protocol.differences(other)
        if diff:
            clashes.append((path, diff))
    return clashes


def load_baseline_top1(path: Path | None, model_column: str = "model",
                       top1_column: str = "top1") -> dict[str, float]:
    """Read reference FP32 top-1 figures for comparison.

    Args:
        path: CSV holding the baseline evaluation, or None.
        model_column: Column naming the model.
        top1_column: Column holding top-1 as a fraction.

    Returns:
        Mapping of model name to top-1, empty when no usable file was given.

    Raises:
        None.
    """
    if path is None or not path.exists():
        return {}
    out: dict[str, float] = {}
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    out[row[model_column]] = float(row[top1_column])
                except (KeyError, TypeError, ValueError):
                    continue
    except OSError:
        return {}
    return out


# ---------------------------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------------------------


def run_accuracy_sweep(runners: dict[str, Runner], images: np.ndarray, labels: np.ndarray,
                       protocol: MeasurementProtocol, out_dir: Path, platform: str,
                       baseline: dict[str, float] | None = None,
                       save_predictions: bool = True,
                       extra: dict[str, dict[str, Any]] | None = None) -> Path:
    """Score every model for one platform and write that platform's accuracy ledger.

    Each model is written as it finishes. Scoring sixteen models over a full validation split on
    an edge device takes long enough that an interruption is likely.

    Args:
        runners: Mapping of model name to an unloaded runner.
        images: uint8 NHWC validation images.
        labels: Matching labels.
        protocol: The accuracy protocol.
        out_dir: This platform's results directory.
        platform: Platform name.
        baseline: Reference FP32 top-1 per model, for the collapse check.
        save_predictions: Write per-model top-5 predictions for later cross-platform agreement.
        extra: Per-model additional columns, e.g. int8_layer_frac carried from the export ledger.

    Returns:
        Path of the written ledger.

    Raises:
        OSError: If the ledger cannot be written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    record_protocol(protocol, out_dir, ACCURACY_PROTOCOL_FILENAME)

    ledger = ResultLedger(out_dir / ACCURACY_LEDGER_FILENAME)
    predictions_dir = out_dir / PREDICTIONS_DIRNAME
    if save_predictions:
        predictions_dir.mkdir(parents=True, exist_ok=True)
    host = host_description()

    for index, (model, runner) in enumerate(sorted(runners.items()), start=1):
        print(f"\n  [{index}/{len(runners)}] {model}", flush=True)
        row: dict[str, Any] = {"model": model, "platform": platform,
                               "protocol_digest": protocol.digest(),
                               "val_digest": protocol.val_digest}
        try:
            with runner:
                print(f"      device: {runner.info.device}  backend: {runner.info.backend}",
                      flush=True)
                row.update(runner.info.as_row())
                scores, predictions = evaluate_model(runner, images, labels,
                                                     protocol.batch_size)
            row.update(scores)
            row.update((extra or {}).get(model, {}))
            row["status"] = "ok"

            if save_predictions:
                target = predictions_dir / f"{model}.npy"
                np.save(target, predictions)
                row["predictions"] = target.name

            for warning in _sanity_warnings(row, (baseline or {}).get(model)):
                print(f"      WARNING: {warning}", flush=True)
                row["warning"] = ((row.get("warning", "") + " | ") if row.get("warning")
                                  else "") + warning
            print(f"      top1 {row['top1']}   top5 {row['top5']}   n {row['n_eval']}",
                  flush=True)

        except (RunnerError, AccuracyError) as exc:
            print(f"      FAILED: {type(exc).__name__}: {exc}", flush=True)
            row.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300]})

        ledger.upsert({**row, **host})
        ledger.flush()

    return ledger.flush()


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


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
        description="Score one platform's compiled models on the validation split.",
        epilog="Accuracy keeps its own protocol and ledger, separate from the latency ones.")

    parser.add_argument("--target", "--platform", dest="target", required=True,
                        choices=sorted(RUNNERS), help="platform to score")
    parser.add_argument("--task", default="classification", help="task (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="images per inference; overridden by a static artefact batch")
    parser.add_argument("--limit", type=int,
                        help="score only the first N images; recorded as a different experiment")
    parser.add_argument("--binaries-root", type=Path, default=DEFAULT_BINARIES)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--val-cache", type=Path, default=DEFAULT_VAL_CACHE)
    parser.add_argument("--val-images", type=Path, help="explicit uint8 NHWC .npy")
    parser.add_argument("--val-labels", type=Path, help="explicit 1-D integer .npy")
    parser.add_argument("--baseline", type=Path,
                        help="CSV of reference FP32 top-1, for the collapse check")
    parser.add_argument("--only", nargs="+", metavar="MODEL")
    parser.add_argument("--threads", type=int, help="CPU runner thread count")
    parser.add_argument("--no-predictions", action="store_true",
                        help="do not write per-model predictions")
    parser.add_argument("--notes", default="")
    parser.add_argument("--allow-protocol-mismatch", action="store_true")
    parser.add_argument("--list", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Score one platform.

    Returns:
        0 on success, 1 when nothing could be scored, 2 when the protocol clashes with accuracy
        results already recorded.

    Raises:
        None.
    """
    args = parse_args(argv)

    print("edgexbench accuracy")
    print(f"  target   : {args.target}")
    print(f"  task     : {args.task}")

    try:
        artifacts = discover_artifacts(args.binaries_root, args.target, args.task, args.only)
    except FileNotFoundError as exc:
        print(f"  {exc}", file=sys.stderr)
        return 1
    if not artifacts:
        print(f"  no artefacts under {args.binaries_root / args.target / args.task}",
              file=sys.stderr)
        return 1
    if args.list:
        for name, path in artifacts.items():
            print(f"  {name:<34} {path}")
        return 0

    try:
        images, labels, digest = load_validation(args.val_cache, args.val_images,
                                                 args.val_labels, args.limit)
    except (FileNotFoundError, AccuracyError) as exc:
        print(f"  {exc}", file=sys.stderr)
        return 1
    print(f"  val set  : {images.shape} labels {labels.shape} "
          f"classes {int(labels.max()) + 1} sha256[:16]={digest}")

    protocol = accuracy_protocol(images, digest, args.batch_size, args.notes)
    print(f"  protocol : {protocol.describe()}")

    out_dir = results_dir(args.results_root, args.target, args.task)
    print(f"  results  : {out_dir}")

    clashes = check_accuracy_comparability(protocol, args.results_root)
    if clashes:
        message = format_clashes(clashes)
        if not args.allow_protocol_mismatch:
            print(f"\n{message}\n  Pass --allow-protocol-mismatch to record anyway.\n",
                  file=sys.stderr)
            return 2
        print(f"\n{message}\n  PROCEEDING UNDER --allow-protocol-mismatch\n", flush=True)

    configure = ((lambda _n, _p: {"threads": args.threads})
                 if args.target == "cpu" and args.threads else None)
    runners = build_runners(args.binaries_root, args.target, args.task, args.only, configure)

    ledger = run_accuracy_sweep(
        runners=runners, images=images, labels=labels, protocol=protocol, out_dir=out_dir,
        platform=args.target, baseline=load_baseline_top1(args.baseline),
        save_predictions=not args.no_predictions,
        extra={name: {"artifact_path": str(path)} for name, path in artifacts.items()})

    print(f"\n{'=' * 72}")
    print(f"  ledger   : {ledger}")
    if not args.no_predictions:
        print(f"  predictions: {out_dir / PREDICTIONS_DIRNAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())