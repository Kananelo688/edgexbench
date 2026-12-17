"""
FILENAME:       tools/ungroup_conv.py

DESCRIPTION:    Rewrite grouped convolutions in an ONNX graph as Split -> N convolutions ->
                Concat, leaving the arithmetic unchanged.
                TFLite expresses a grouped convolution as CONV_2D operator version 6, which the
                Edge TPU compiler's embedded TFLite 2.5 parser cannot register, so a model
                containing one is rejected before any graph analysis. The decomposition is
                algebraically identical - each group already convolves its own channel block
                against its own filters - and converts to operator versions that parser knows.
                Depthwise convolutions are left alone: they have a dedicated TFLite operator
                and decomposing them would replace one efficient op with hundreds.
AUTHOR:         Kananelo Chabeli

DATE-CREATED:   2026-12-17
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

#: Split gained a num_outputs attribute in opset 18. Below that the operator divides its input
#: into equal parts according to how many outputs it declares, and passing the attribute
#: produces a graph that fails the checker.
SPLIT_NUM_OUTPUTS_OPSET: int = 18


def graph_opset(model: onnx.ModelProto) -> int:
    """Read the default-domain opset version of a model.

    Args:
        model: Loaded ONNX model.

    Returns:
        The opset version for the default domain, or 0 when it is not declared.
    """
    for entry in model.opset_import:
        if entry.domain in ("", "ai.onnx"):
            return int(entry.version)
    return 0


def conv_group(node: onnx.NodeProto) -> int:
    """Read a Conv node's group attribute.

    Args:
        node: A Conv node.

    Returns:
        The group count, defaulting to 1 when the attribute is absent.
    """
    for attr in node.attribute:
        if attr.name == "group":
            return int(attr.i)
    return 1


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, list[dict[str, Any]]]:
    """Replace every genuine grouped convolution with an equivalent decomposition.

    Args:
        model: Loaded ONNX model, modified in place.

    Returns:
        The model and one record per rewritten convolution.

    Raises:
        ValueError: If a grouped convolution's weights are not a graph initializer, since the
            decomposition has to slice them at build time.
    """
    graph = model.graph
    opset = graph_opset(model)
    initializers = {init.name: numpy_helper.to_array(init) for init in graph.initializer}

    new_nodes: list[onnx.NodeProto] = []
    rewritten: list[dict[str, Any]] = []
    consumed_initializers: set[str] = set()

    for index, node in enumerate(graph.node):
        if node.op_type != "Conv":
            new_nodes.append(node)
            continue

        groups = conv_group(node)
        weight_name = node.input[1]

        if groups <= 1:
            new_nodes.append(node)
            continue
        if weight_name not in initializers:
            raise ValueError(
                f"{node.name or node.output[0]}: grouped Conv whose weights are not an "
                f"initializer; this pass cannot slice a runtime tensor")

        weights = initializers[weight_name]
        if weights.ndim != 4:
            new_nodes.append(node)
            continue

        out_channels, in_per_group = int(weights.shape[0]), int(weights.shape[1])
        in_channels = in_per_group * groups

        # A depthwise convolution is the degenerate case group == in_channels. TFLite has
        # DEPTHWISE_CONV_2D for it, at an operator version the compiler accepts, so rewriting
        # it would trade one supported operator for in_channels unsupported-by-nothing ones.
        if groups == in_channels:
            new_nodes.append(node)
            continue

        # The node's own name is used as a prefix, falling back to its output when unnamed:
        # anonymous nodes would collide and, more practically, a converter error names the node
        # it failed on, so these must stay identifiable.
        stem = node.name or f"conv{index}_{node.output[0]}"
        stem = stem.replace("/", "_")

        # --- 1. split the input along the channel axis 
        split_outputs = [f"{stem}_split_{g}" for g in range(groups)]
        split_kwargs: dict[str, Any] = {"axis": 1}
        if opset >= SPLIT_NUM_OUTPUTS_OPSET:
            split_kwargs["num_outputs"] = groups
        new_nodes.append(helper.make_node(
            "Split", inputs=[node.input[0]], outputs=split_outputs,
            name=f"{stem}_split", **split_kwargs))

        # --- 2. one ordinary convolution per group 
        weight_parts = np.split(weights, groups, axis=0)
        bias_parts = None
        if len(node.input) > 2 and node.input[2]:
            if node.input[2] not in initializers:
                raise ValueError(f"{stem}: grouped Conv with a non-initializer bias")
            bias_parts = np.split(initializers[node.input[2]], groups, axis=0)
            consumed_initializers.add(node.input[2])
        consumed_initializers.add(weight_name)

        conv_outputs: list[str] = []
        for g in range(groups):
            sub_weight = f"{weight_name}_g{g}"
            graph.initializer.append(numpy_helper.from_array(weight_parts[g], sub_weight))
            conv_inputs = [split_outputs[g], sub_weight]
            if bias_parts is not None:
                sub_bias = f"{node.input[2]}_g{g}"
                graph.initializer.append(numpy_helper.from_array(bias_parts[g], sub_bias))
                conv_inputs.append(sub_bias)

            sub_output = f"{stem}_conv_g{g}"
            conv_outputs.append(sub_output)
            sub_node = helper.make_node(
                "Conv", inputs=conv_inputs, outputs=[sub_output], name=f"{stem}_conv_{g}")
            # make_node turns keyword arguments into attributes, so an existing AttributeProto
            # list cannot be passed through it; the attributes are copied onto the node after
            # construction. Every attribute but group is carried over verbatim, because
            # strides, pads and dilations all still apply to each group.
            sub_node.attribute.extend(a for a in node.attribute if a.name != "group")
            sub_node.attribute.append(helper.make_attribute("group", 1))
            new_nodes.append(sub_node)

        # --- 3. concatenate the group outputs 
        new_nodes.append(helper.make_node(
            "Concat", inputs=conv_outputs, outputs=list(node.output),
            name=f"{stem}_concat", axis=1))

        rewritten.append({"node": stem, "groups": groups, "in_channels": in_channels,
                          "out_channels": out_channels,
                          "kernel": [int(v) for v in weights.shape[2:]]})

    del graph.node[:]
    graph.node.extend(new_nodes)

    # The original grouped weights are now unreferenced. Leaving them behind inflates the file
    # and, more importantly, misleads anyone inspecting the graph into thinking a grouped
    # convolution survived.
    if consumed_initializers:
        keep = [init for init in graph.initializer if init.name not in consumed_initializers]
        del graph.initializer[:]
        graph.initializer.extend(keep)

    return model, rewritten


def verify(original_path: Path, rewritten_path: Path, seed: int = 0) -> dict[str, float]:
    """Check that the rewritten graph computes the same function as the original.

    The decomposition is only sound if it is exact. Asserting that in the thesis without
    measuring it would be an unverified claim about trained weights, so the two graphs are run
    against identical random inputs and compared.

    Args:
        original_path: Path of the source graph.
        rewritten_path: Path of the rewritten graph.
        seed: Seed for the random input.

    Returns:
        Mapping with the maximum absolute difference and the output magnitude for scale.

    Raises:
        RuntimeError: If onnxruntime cannot load either graph.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    before = ort.InferenceSession(str(original_path), options,
                                  providers=["CPUExecutionProvider"])
    after = ort.InferenceSession(str(rewritten_path), options,
                                 providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(seed)
    feeds = {}
    for spec in before.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in spec.shape]
        feeds[spec.name] = rng.standard_normal(shape).astype(np.float32)

    out_before = before.run(None, feeds)
    out_after = after.run(None, feeds)
    dmax = max(float(np.abs(a - b).max()) for a, b in zip(out_before, out_after))
    scale = max(float(np.abs(a).max()) for a in out_before)
    return {"dmax": dmax, "out_absmax": scale}


def main(argv: list[str] | None = None) -> int:
    """Rewrite one graph and report what changed.

    Args:
        argv: Command-line arguments. None reads sys.argv.

    Returns:
        0 on success, non-zero when the rewrite failed its own parity check.
    """
    parser = argparse.ArgumentParser(
        description="Decompose grouped convolutions so TFLite emits CONV_2D v3 instead of v6.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-5,
                        help="maximum absolute output difference accepted")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the numerical parity check (not recommended)")
    args = parser.parse_args(argv)

    model = onnx.load(str(args.input))
    opset = graph_opset(model)
    model, rewritten = rewrite(model)

    if not rewritten:
        print(f"{args.input.name}: no grouped convolutions found; nothing to do")
        return 0

    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))

    print(f"{args.input.name} -> {args.output.name}   opset {opset}")
    print(f"  rewrote {len(rewritten)} grouped convolution(s):")
    for record in rewritten[:8]:
        print(f"    {record['node'][:52]:52s} g={record['groups']} "
              f"{record['in_channels']}->{record['out_channels']} k={record['kernel']}")
    if len(rewritten) > 8:
        print(f"    ... and {len(rewritten) - 8} more")

    if args.no_verify:
        print("  parity check SKIPPED")
        return 0

    result = verify(args.input, args.output)
    ok = result["dmax"] <= args.tolerance
    print(f"  parity: dmax={result['dmax']:.3e} against outputs of magnitude "
          f"{result['out_absmax']:.3e}  ->  {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())