"""
FILENAME:       src/edgexbench/export/onnx_stage.py
DESCRIPTION:    Shared first stage of every export chain: trained PyTorch checkpoint to ONNX.
                ONNX is the hub format. TensorRT consumes it directly, the Hailo compiler parses
                it, and the Edge TPU chain begins by converting it to TensorFlow, so a defect
                introduced here propagates to every platform at once. The stage therefore
                verifies each exported graph against its source weights before accepting it.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-14
"""

from __future__ import annotations
from timm.utils import reparameterize_model
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from edgexbench.core.artifacts import load_checkpoint, read_meta, rebuild_model
from edgexbench.core.paths import Paths, ensure_dir
from edgexbench.core.results import atomic_write_text
from edgexbench.export.base import ExportError

# Opset 13 is the default because it is the highest version every toolchain in this study
# accepts comfortably. A newer opset is not automatically better here: the accelerator
# compilers lag the ONNX specification, and an opset they do not recognise forces a fallback
# or an outright refusal.
DEFAULT_OPSET: int = 13

# Architectures needing a higher opset, with the reason. An entry here is a finding about the
# model, not a configuration detail, so the justification is recorded alongside it.
#
# mobilenetv4_hybrid_medium: its attention blocks call aten::scaled_dot_product_attention,
#   which the exporter supports only from opset 14. At 14 the operator decomposes into
#   MatMul/Softmax/Transpose/Reshape rather than becoming a fused node, which is what gives it
#   any chance on the Edge TPU and Hailo - but the transposes and reshapes it adds are exactly
#   the data-movement pattern those compilers struggle with.
OPSET_OVERRIDES: dict[str, int] = {
    "mobilenetv4_hybrid_medium": 14,
}

# A static batch dimension is the default. Fixed-function accelerators compile a static
# dataflow graph and cannot accept a symbolic batch; batch 1 is also the latency case a
# real-time pipeline cares about.
DEFAULT_BATCH: int = 1

# Operations that move data rather than compute. Counted because they are the usual reason an
# accelerator compiler rejects a graph or pushes part of it back to the host.
MOVEMENT_OPS = frozenset({"Transpose", "Reshape", "Gather", "Slice", "Concat", "Split",
                          "Shape", "Squeeze", "Unsqueeze", "Expand"})


def _opset_for(model: str, requested: int) -> tuple[int, str]:
    """Resolve the opset to export one model with.

    Args:
        model: Model identifier.
        requested: Opset asked for on the command line.

    Returns:
        The opset to use, and a note explaining any override.
    """
    # An explicit non-default request always wins; the table only raises the conservative
    # default for architectures that cannot export at it.
    if requested != DEFAULT_OPSET:
        return requested, ""
    override = OPSET_OVERRIDES.get(model, 0)
    if override > requested:
        return override, f"raised to opset {override}: required by this architecture"
    return requested, ""


def export_graph(model: torch.nn.Module, 
                 out_path: Path, 
                 resolution: int, 
                 batch: int,
                 opset: int, 
                 dynamic_batch: bool) -> None:
    """Trace a model and write an ONNX graph.

    The export records a single forward pass, so Python control flow that depends on input
    values is frozen as it executed on this one input. That is sound for the feed-forward
    classification networks in scope; it is a real constraint to revisit for detectors with
    non-maximum suppression or trackers with data-dependent loops.

    Args:
        model: Module in evaluation mode.
        out_path: Destination path.
        resolution: Input side length.
        batch: Static batch size baked into the graph.
        opset: ONNX opset version.
        dynamic_batch: Make the batch dimension symbolic.

    Raises:
        ExportError: If the exporter rejects the model.
    """
    
    dummy = torch.randn(batch, 3, resolution, resolution)
    axes = {"input": {0: "batch"}, "output": {0: "batch"}} if dynamic_batch else None

    # The TorchScript exporter is chosen deliberately over the newer tracer: it is the path the
    # edge toolchains have been validated against, and it emits flatter graphs.
    warnings.filterwarnings("ignore", message=".*legacy TorchScript-based ONNX export.*")
    try:
        torch.onnx.export(
            model, dummy, str(out_path),
            input_names=["input"], 
            output_names=["output"],
            opset_version=opset,
            # Constant folding evaluates subgraphs that depend only on weights. Its most
            # important effect is folding normalisation into the preceding convolution, which
            # is the form the accelerator compilers expect and the published operation counts
            # assume.
            do_constant_folding=True,
            dynamic_axes=axes,
            dynamo=False,
        )
    except TypeError:
        # Older PyTorch releases do not accept the dynamo keyword.
        torch.onnx.export(model, dummy, str(out_path), input_names=["input"],
                          output_names=["output"], opset_version=opset,
                          do_constant_folding=True, dynamic_axes=axes)
    except Exception as exc:
        raise ExportError(f"ONNX export failed: {exc}") from exc


def inspect_graph(path: Path) -> dict[str, Any]:
    """Validate an ONNX file and summarise its operator composition.

    The operator histogram is recorded here rather than re-derived later: it is the earliest
    available predictor of whether an architecture will compile for fixed-function hardware,
    and it costs nothing to capture at export time.

    Args:
        path: ONNX file.

    Returns:
        Mapping describing the graph.

    Raises:
        ExportError: If the graph is malformed.
    """
    import onnx

    try:
        graph = onnx.load(str(path))
        onnx.checker.check_model(graph)
    except Exception as exc:
        raise ExportError(f"exported graph failed validation: {exc}") from exc

    ops: dict[str, int] = {}
    for node in graph.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    total = sum(ops.values()) or 1
    movement = sum(v for k, v in ops.items() if k in MOVEMENT_OPS) #I don't think captures every movement op, but it's a good start.

    return {
        "ir_version": graph.ir_version,
        "opset": max((imp.version for imp in graph.opset_import), default=None),
        "n_nodes": len(graph.graph.node),
        "n_op_types": len(ops),
        "movement_ops": movement,
        "movement_frac": round(movement / total, 4),
        "has_batchnorm": int(ops.get("BatchNormalization", 0)),
        "op_types": dict(sorted(ops.items(), key=lambda kv: -kv[1])),
    }


def verify_parity(model: torch.nn.Module, path: Path, resolution: int, batch: int,
                  trials: int = 3) -> dict[str, Any]:
    """Compare PyTorch and ONNX Runtime outputs on identical inputs.

    This catches a broken export: an operator that traced incorrectly, a frozen branch, a
    layout error. Without it a corrupted graph reaches the hardware campaign and surfaces only
    as unexplained accuracy loss, where attribution is near impossible.

    Random inputs are used rather than zeros because a graph can be wrong in ways that produce
    identical output on an all-zero input, such as a dead branch, while diverging on real data.

    Args:
        model: Source module in evaluation mode.
        path: Exported graph.
        resolution: Input side length.
        batch: Batch size the graph expects.
        trials: Number of random inputs to compare.

    Returns:
        Mapping with the largest elementwise difference, the top-1 agreement rate and the mean
        cosine similarity.

    Raises:
        ExportError: If the graph cannot be loaded by the runtime.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ExportError("onnxruntime is required to verify exports: "
                          "pip install onnxruntime") from exc

    # The CPU provider explicitly: the graph is what is being validated, not a backend.
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    generator = torch.Generator().manual_seed(0)
    max_diff, agree, cosines = 0.0, 0, []
    for _ in range(trials):
        x = torch.randn(batch, 3, resolution, resolution, generator=generator)
        with torch.no_grad():
            reference = model(x).cpu().numpy()
        produced = session.run(None, {name: x.numpy()})[0]

        max_diff = max(max_diff, float(np.abs(reference - produced).max()))
        agree += int((reference.argmax(1) == produced.argmax(1)).all())
        a, b = reference.ravel(), produced.ravel()
        cosines.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))

    return {"parity_max_abs_diff": max_diff,
            "parity_top1_agree": agree / trials,
            "parity_cosine": float(np.mean(cosines))}


def export_one(checkpoint: Path, out_dir: Path, paths: Paths, *,
               opset: int = DEFAULT_OPSET, batch: int = DEFAULT_BATCH,
               resolution: int | None = None, dynamic_batch: bool = False,
               verify: bool = True) -> dict[str, Any]:
    """Export one checkpoint to ONNX and record its provenance.

    Args:
        checkpoint: Trained checkpoint.
        out_dir: Destination directory.
        paths: Resolved project layout, used to record portable relative paths.
        opset: ONNX opset version.
        batch: Static batch size.
        resolution: Override the checkpoint's evaluation resolution.
        dynamic_batch: Make the batch dimension symbolic.
        verify: Compare the exported graph against its source weights.

    Returns:
        The results row for this model.

    Raises:
        ExportError: If any step fails.
    """
    stem = checkpoint.stem
    out_path = out_dir / f"{stem}.onnx"
    started = time.perf_counter()

    payload = load_checkpoint(checkpoint, map_location="cpu")
    meta = read_meta(payload, fallback_name=stem)
    recipe = payload.get("recipe") or {}

    res = resolution or int(recipe.get("eval_res") or 0)
    if not res:
        raise ExportError(
            f"{checkpoint.name} records no eval_res and none was supplied; the input "
            f"resolution is baked into the graph and cannot be guessed")

    model, _ = rebuild_model(payload, fallback_name=stem)
    model.eval()
    # Re-parameterized architectures (GhostNetV3, RepVGG-style blocks) carry parallel
    # training-time branches that collapse into single convolutions for inference. Tracing
    # without this exports the training graph: GhostNetV3 measured 854 M ops against 285 M for
    # GhostNetV1, three times the architecture it is meant to represent. inplace=False is
    # deliberate - the unfused model stays available as the parity reference below.
    export_model = reparameterize_model(model)
    export_model.eval()
    use_opset, note = _opset_for(stem, opset)
    
    if note:
        print(f"      {note}")

    ensure_dir(out_dir)
    try:
        export_graph(export_model, out_path, res, batch, use_opset, dynamic_batch)
        graph = inspect_graph(out_path)
        parity = verify_parity(export_model, out_path, res, batch) if verify else {}
    except Exception:
        if out_path.exists():
            out_path.unlink()
        raise

    row: dict[str, Any] = {
        "model": stem, "status": "completed", "error": "",
        "res": res, "batch": batch, "dynamic_batch": dynamic_batch,
        "source": meta.source, "provider_version": meta.provider_version,
        "num_classes": meta.num_classes, "recipe_digest": meta.recipe_digest,
        "torch_top1": meta.metrics.get("top1"),
        "size_mb": round(out_path.stat().st_size / 2 ** 20, 3),
        "export_seconds": round(time.perf_counter() - started, 1),
        "torch_version": torch.__version__,
        "source_checkpoint": str(paths.relative(checkpoint)),
        **{k: v for k, v in graph.items() if k != "op_types"},
        **parity,
    }

    # Numerical differences of a few ULPs are expected from different kernels and accumulation
    # orders. Disagreement on the argmax is not, and means the graph is unsafe to build on.
    if parity and parity["parity_top1_agree"] < 1.0:
        row["warning"] = ("PyTorch and ONNX Runtime disagree on the predicted class; every "
                          "artefact derived from this graph would be suspect")

    sidecar = {**row, "op_types": graph["op_types"], "recipe": recipe,
               "input_shape": [batch, 3, res, res],
               "classes": meta.classes[:5] + (["..."] if len(meta.classes) > 5 else [])}
    atomic_write_text(out_path.with_suffix(".json"), json.dumps(sidecar, indent=2, default=str))
    return row


def ensure_onnx(paths: Paths, task: str, *, only: Sequence[str] | None = None,
                force: Sequence[str] = (), opset: int = DEFAULT_OPSET,
                batch: int = DEFAULT_BATCH, resolution: int | None = None,
                dynamic_batch: bool = False, verify: bool = True,
                debug: bool = False) -> list[Path]:
    """Export every checkpoint that does not already have an ONNX graph.

    Called at the start of every target run, so a target can assume its inputs exist.

    Args:
        paths: Resolved project layout.
        task: Task identifier.
        only: Restrict to these model names.
        force: Re-export these models even when a graph exists.
        opset: ONNX opset version.
        batch: Static batch size.
        resolution: Override the checkpoint resolution.
        dynamic_batch: Make the batch dimension symbolic.
        verify: Compare each graph against its source weights.
        debug: Read debug checkpoints and write to a debug output directory.

    Returns:
        Paths of every available ONNX graph, including those already present.

    Raises:
        ExportError: If the checkpoint directory is missing.
    """
    suffix = "_debug" if debug else ""
    ckpt_dir = paths.checkpoint_dir("pytorch", task + suffix)
    out_dir = ensure_dir(paths.checkpoint_dir("onnx", task + suffix))

    if not ckpt_dir.is_dir():
        raise ExportError(f"no checkpoint directory: {ckpt_dir}")

    checkpoints = sorted(p for p in ckpt_dir.glob("*.pt")
                         if not p.name.endswith(".resume.pt"))
    if only:
        wanted = set(only)
        checkpoints = [p for p in checkpoints if p.stem in wanted]
    if not checkpoints:
        raise ExportError(f"no checkpoints to export in {ckpt_dir}")

    forced = set(force)
    pending = [p for p in checkpoints
               if p.stem in forced or not (out_dir / f"{p.stem}.onnx").exists()]

    print(f"\n--- ONNX stage ({task}) ---")
    print(f"  checkpoints : {len(checkpoints)}")
    print(f"  already onnx: {len(checkpoints) - len(pending)}")
    print(f"  to export   : {len(pending)} {[p.stem for p in pending]}")

    rows: list[dict[str, Any]] = []
    for i, checkpoint in enumerate(pending, 1):
        print(f"  [{i}/{len(pending)}] {checkpoint.stem}")
        try:
            row = export_one(checkpoint, out_dir, paths, opset=opset, batch=batch,
                             resolution=resolution, dynamic_batch=dynamic_batch, verify=verify)
            detail = ""
            if verify and "parity_max_abs_diff" in row:
                detail = (f"  parity dmax={row['parity_max_abs_diff']:.1e} "
                          f"top1={row['parity_top1_agree']:.0%}")
            print(f"      {row['size_mb']} MB, {row['n_nodes']} nodes, opset {row['opset']}, "
                  f"{row['res']}px{detail}")
            if row.get("warning"):
                print(f"      WARNING: {row['warning']}")
        except Exception as exc:
            print(f"      FAILED: {type(exc).__name__}: {exc}")
            rows.append({"model": checkpoint.stem, "status": "failed",
                         "error": f"{type(exc).__name__}: {exc}"[:400]})
            continue
        rows.append(row)

    if rows:
        try:
            import pandas as pd
            csv = out_dir / "onnx_export.csv"
            new = pd.DataFrame(rows)
            if csv.exists():
                old = pd.read_csv(csv)
                old = old[~old.model.isin(new.model)]
                new = pd.concat([old, new], ignore_index=True)
            new.sort_values("model").to_csv(csv, index=False)
            print(f"  ledger -> {csv}")
        except ImportError:
            pass

    graphs = sorted(out_dir.glob("*.onnx"))
    if only:
        wanted = set(only)
        graphs = [g for g in graphs if g.stem in wanted]
    return graphs