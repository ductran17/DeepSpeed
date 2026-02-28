# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""Utility functions for working with :class:`UnifiedGraph` objects.

This module provides helpers for:

* **Visualization** — human-readable text representations of graphs.
* **Validation** — consistency and soundness checks.
* **Annotation** — writing ZeRO-3 parameter IDs and pipeline stage IDs
  into the graph (the bridge between Merak partitioning and DeepCompile).
* **Graph analysis** — statistics, dependency queries, subgraph extraction.
* **Debugging** — diff / compare two graphs.

Typical usage::

    from deepspeed.compile.merak_integration.graph_utils import (
        annotate_stage_ids,
        annotate_zero3_ids,
        find_cross_stage_edges,
        get_graph_stats,
        visualize_graph,
    )

    # After Merak partitioning, node_to_stage maps node_name → stage_id
    annotate_stage_ids(unified_graph, node_to_stage)

    # After ZeRO-3 param registration, param_to_ds_id maps param_name → ds_id
    annotate_zero3_ids(unified_graph, param_to_ds_id)

    # Inspect
    print(visualize_graph(unified_graph))
    stats = get_graph_stats(unified_graph)
    cross_edges = find_cross_stage_edges(unified_graph)
"""

from __future__ import annotations

import io
import textwrap
from collections import defaultdict
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from deepspeed.utils import logger

from .graph_converter import (
    GraphValidationError,
    NodeMetadata,
    UnifiedGraph,
    UnifiedNode,
    _collect_node_refs,
)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def visualize_graph(
    graph: UnifiedGraph,
    show_metadata: bool = True,
    show_args: bool = True,
    max_arg_len: int = 60,
) -> str:
    """Render *graph* as a human-readable text table.

    Args:
        graph: The graph to visualize.
        show_metadata: If ``True``, include shape / dtype / stage / ds_id
            columns.
        show_args: If ``True``, include abbreviated argument lists.
        max_arg_len: Maximum number of characters for the args column.

    Returns:
        Multi-line string suitable for ``print()`` or ``logger.info()``.

    Example output::

        UnifiedGraph  —  42 nodes  |  source=dynamo
        ┌─────────────────────────┬──────────────┬───────────────────┬─────────┬──────────┐
        │ name                    │ op           │ shape/dtype       │ stage   │ ds_id    │
        ├─────────────────────────┼──────────────┼───────────────────┼─────────┼──────────┤
        │ x                       │ placeholder  │ [2,4] f32 cpu     │ –       │ –        │
        │ linear_weight           │ get_attr     │ [8,4] f32 cpu     │ –       │ 0        │
        │ addmm                   │ call_func    │ [2,8] f32 cpu     │ 0       │ –        │
        …
    """
    buf = io.StringIO()
    n = len(graph.nodes)
    meta_str = "  |  " + "  ".join(f"{k}={v}" for k, v in graph.metadata.items()) if graph.metadata else ""
    buf.write(f"\nUnifiedGraph — {n} nodes{meta_str}\n")

    # Column headers
    col_name = 32
    col_op = 14
    col_shape = 20
    col_stage = 7
    col_ds = 7
    col_args = max_arg_len

    sep = "─"
    header_parts = [
        f"{'name':<{col_name}}",
        f"{'op':<{col_op}}",
    ]
    if show_metadata:
        header_parts += [f"{'shape/dtype':<{col_shape}}", f"{'stage':<{col_stage}}", f"{'ds_id':<{col_ds}}"]
    if show_args:
        header_parts.append(f"{'args':<{col_args}}")

    header = "  ".join(header_parts)
    divider = sep * len(header)
    buf.write(divider + "\n")
    buf.write(header + "\n")
    buf.write(divider + "\n")

    for node in graph.nodes.values():
        m = node.metadata
        # Shape/dtype column
        if m.shape is not None:
            shape_s = "x".join(str(d) for d in m.shape)
            dtype_s = (m.dtype or "").replace("torch.", "")
            device_s = (m.device or "").replace("cuda:", "cu").replace("cpu", "cpu")
            shape_col = f"[{shape_s}] {dtype_s} {device_s}"
        else:
            shape_col = "–"

        stage_col = str(m.stage_id) if m.stage_id is not None else "–"
        ds_col = str(m.ds_id) if m.ds_id is not None else "–"

        # Args column: stringify serialized args briefly
        args_col = _args_to_str(node.args, max_arg_len)

        row_parts = [
            f"{node.name:<{col_name}}",
            f"{node.op:<{col_op}}",
        ]
        if show_metadata:
            row_parts += [
                f"{shape_col:<{col_shape}}",
                f"{stage_col:<{col_stage}}",
                f"{ds_col:<{col_ds}}",
            ]
        if show_args:
            row_parts.append(f"{args_col:<{col_args}}")

        buf.write("  ".join(row_parts) + "\n")

    buf.write(divider + "\n")
    return buf.getvalue()


def _args_to_str(args: list, max_len: int) -> str:
    """Produce a short human-readable representation of serialized args.

    Args:
        args: Serialized argument list from :class:`UnifiedNode`.
        max_len: Maximum string length (truncated with ``…`` if exceeded).

    Returns:
        Abbreviated string.
    """

    def _fmt(a: Any) -> str:
        if isinstance(a, dict):
            if "__node__" in a:
                return a["__node__"]
            if "__tuple__" in a:
                return "(" + ", ".join(_fmt(x) for x in a["__tuple__"]) + ")"
            if "__repr__" in a:
                return a["__repr__"][:20]
            if "__dtype__" in a:
                return a["__dtype__"]
            return "{…}"
        if isinstance(a, list):
            return "[" + ", ".join(_fmt(x) for x in a) + "]"
        return repr(a)

    parts = [_fmt(a) for a in args]
    result = ", ".join(parts)
    if len(result) > max_len:
        result = result[:max_len - 1] + "…"
    return result


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_graph(graph: UnifiedGraph, check_stages: bool = False) -> List[str]:
    """Perform a comprehensive validation of *graph* and return a list of
    warning / error messages.

    Unlike :meth:`UnifiedGraph.validate` which raises on the first error,
    this function collects *all* issues before returning.

    Args:
        graph: Graph to validate.
        check_stages: If ``True``, additionally check that all non-output
            nodes have a ``stage_id`` assigned.

    Returns:
        List of issue strings.  Empty list means the graph is clean.
    """
    issues: List[str] = []
    defined: Set[str] = set()

    # 1. Input names
    for inp in graph.input_names:
        if inp not in graph.nodes:
            issues.append(f"ERROR: input_name '{inp}' not found in nodes")

    # 2. Output names
    for out in graph.output_names:
        if isinstance(out, str) and out and out not in graph.nodes:
            issues.append(f"ERROR: output_name '{out}' not found in nodes")

    # 3. Topological ordering and dangling references
    for name, node in graph.nodes.items():
        refs = _collect_node_refs(node.args) | _collect_node_refs(node.kwargs)
        for ref in refs:
            if ref in graph.nodes and ref not in defined:
                issues.append(f"ERROR: Node '{name}' references '{ref}' before definition")
        defined.add(name)

    # 4. Duplicate node names (impossible with OrderedDict, but sanity check)
    seen: Set[str] = set()
    for name in graph.nodes:
        if name in seen:
            issues.append(f"ERROR: Duplicate node name '{name}'")
        seen.add(name)

    # 5. Stage assignment completeness
    if check_stages:
        for name, node in graph.nodes.items():
            if node.op not in ("placeholder", "output") and node.metadata.stage_id is None:
                issues.append(f"WARNING: Node '{name}' (op={node.op}) has no stage_id")

    if not issues:
        logger.debug("[graph_utils] validate_graph: no issues found")
    else:
        logger.warning(f"[graph_utils] validate_graph: {len(issues)} issue(s) found")
    return issues


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------


def annotate_stage_ids(graph: UnifiedGraph, node_to_stage: Dict[str, int]) -> int:
    """Write pipeline stage assignments into the graph's node metadata.

    This bridges Merak's partitioning output (a ``node_name → stage_id``
    mapping) with :class:`UnifiedGraph`.  After calling this function,
    :class:`~deepspeed.compile.merak_integration.graph_converter.GraphConverter`
    ``unified_to_fx`` will propagate ``stage_id`` back into ``node.meta``.

    Args:
        graph: Graph to annotate in-place.
        node_to_stage: Mapping from node name to pipeline stage index.

    Returns:
        Number of nodes annotated.

    Raises:
        KeyError: If a node name in *node_to_stage* is not in *graph*.
    """
    count = 0
    for node_name, stage_id in node_to_stage.items():
        if node_name not in graph.nodes:
            raise KeyError(f"annotate_stage_ids: node '{node_name}' not found in graph")
        graph.nodes[node_name].metadata.stage_id = stage_id
        count += 1
    logger.debug(f"[graph_utils] annotate_stage_ids: annotated {count} nodes")
    return count


def annotate_zero3_ids(
    graph: UnifiedGraph,
    param_to_ds_id: Dict[str, int],
    param_name_key: str = "ds_param_name",
) -> int:
    """Write ZeRO-3 parameter IDs into the graph's node metadata.

    Matches graph nodes against *param_to_ds_id* using either the node
    name or the ``ds_param_name`` stored in :class:`NodeMetadata`.

    Args:
        graph: Graph to annotate in-place.
        param_to_ds_id: Mapping from parameter name to ZeRO-3 ``ds_id``.
        param_name_key: Which field in :class:`NodeMetadata` to match
            against *param_to_ds_id* keys (default ``"ds_param_name"``).

    Returns:
        Number of nodes annotated.
    """
    count = 0
    for node_name, node in graph.nodes.items():
        # Try matching by node name first
        if node_name in param_to_ds_id:
            node.metadata.ds_id = param_to_ds_id[node_name]
            node.metadata.ds_param_name = node_name
            count += 1
            continue
        # Try matching by stored ds_param_name
        stored_name = node.metadata.ds_param_name
        if stored_name and stored_name in param_to_ds_id:
            node.metadata.ds_id = param_to_ds_id[stored_name]
            count += 1
    logger.debug(f"[graph_utils] annotate_zero3_ids: annotated {count} nodes")
    return count


# ---------------------------------------------------------------------------
# Graph analysis
# ---------------------------------------------------------------------------


def get_graph_stats(graph: UnifiedGraph) -> Dict[str, Any]:
    """Compute summary statistics for *graph*.

    Args:
        graph: Source graph.

    Returns:
        Dictionary with the following keys:

        * ``total_nodes`` – total node count.
        * ``op_counts`` – dict mapping op kind → count.
        * ``num_inputs`` – number of placeholder nodes.
        * ``num_outputs`` – number of output values.
        * ``num_stages`` – number of distinct pipeline stages (0 if not
          annotated).
        * ``nodes_with_ds_id`` – count of nodes with a ZeRO-3 ds_id.
        * ``nodes_with_shape`` – count of nodes with shape metadata.
        * ``cross_stage_edges`` – count of edges crossing stage boundaries.
    """
    op_counts: Dict[str, int] = defaultdict(int)
    nodes_with_ds_id = 0
    nodes_with_shape = 0

    for node in graph.nodes.values():
        op_counts[node.op] += 1
        if node.metadata.ds_id is not None:
            nodes_with_ds_id += 1
        if node.metadata.shape is not None:
            nodes_with_shape += 1

    cross_edges = find_cross_stage_edges(graph)

    return {
        "total_nodes": len(graph.nodes),
        "op_counts": dict(op_counts),
        "num_inputs": len(graph.input_names),
        "num_outputs": len(graph.output_names),
        "num_stages": graph.num_stages(),
        "nodes_with_ds_id": nodes_with_ds_id,
        "nodes_with_shape": nodes_with_shape,
        "cross_stage_edges": len(cross_edges),
    }


def find_cross_stage_edges(graph: UnifiedGraph) -> List[Tuple[str, str, int, int]]:
    """Find all edges that cross pipeline stage boundaries.

    An edge is a producer → consumer relationship where the producer's
    ``stage_id`` differs from the consumer's ``stage_id``.

    Args:
        graph: Annotated graph (stage IDs must be set).

    Returns:
        List of ``(producer_name, consumer_name, producer_stage, consumer_stage)``
        tuples.  Empty if no stage boundaries are crossed, or if stage IDs
        are not annotated.
    """
    edges: List[Tuple[str, str, int, int]] = []
    for name, node in graph.nodes.items():
        consumer_stage = node.metadata.stage_id
        if consumer_stage is None:
            continue
        refs = _collect_node_refs(node.args) | _collect_node_refs(node.kwargs)
        for ref in refs:
            if ref not in graph.nodes:
                continue
            producer_stage = graph.nodes[ref].metadata.stage_id
            if producer_stage is not None and producer_stage != consumer_stage:
                edges.append((ref, name, producer_stage, consumer_stage))
    return edges


def get_node_dependencies(graph: UnifiedGraph, node_name: str, transitive: bool = False) -> Set[str]:
    """Return the set of node names that *node_name* depends on.

    Args:
        graph: Source graph.
        node_name: Name of the node to query.
        transitive: If ``True``, return the full transitive closure of
            dependencies (all ancestors).  If ``False``, return only
            immediate predecessors.

    Returns:
        Set of node names.

    Raises:
        KeyError: If *node_name* is not in *graph*.
    """
    if node_name not in graph.nodes:
        raise KeyError(f"Node '{node_name}' not found in graph")

    def _direct_deps(n: str) -> Set[str]:
        node = graph.nodes[n]
        refs = _collect_node_refs(node.args) | _collect_node_refs(node.kwargs)
        return refs & graph.nodes.keys()

    if not transitive:
        return _direct_deps(node_name)

    visited: Set[str] = set()
    stack = [node_name]
    while stack:
        current = stack.pop()
        for dep in _direct_deps(current):
            if dep not in visited:
                visited.add(dep)
                stack.append(dep)
    return visited


def extract_subgraph(graph: UnifiedGraph, stage_id: int) -> UnifiedGraph:
    """Extract a sub-graph containing only nodes assigned to *stage_id*.

    Cross-stage inputs to this sub-graph become ``placeholder`` nodes in
    the extracted graph.  Cross-stage outputs are tracked in the returned
    graph's ``output_names``.

    Args:
        graph: Fully annotated source graph.
        stage_id: Pipeline stage index to extract.

    Returns:
        New :class:`UnifiedGraph` containing only the nodes of *stage_id*.

    Raises:
        ValueError: If *stage_id* does not appear in *graph*.
    """
    from collections import OrderedDict

    stage_node_names: Set[str] = {
        name
        for name, node in graph.nodes.items()
        if node.metadata.stage_id == stage_id
    }
    if not stage_node_names:
        raise ValueError(f"No nodes found for stage_id={stage_id}")

    # Find external inputs (dependencies from other stages / inputs)
    external_inputs: List[str] = []
    for name in stage_node_names:
        node = graph.nodes[name]
        refs = _collect_node_refs(node.args) | _collect_node_refs(node.kwargs)
        for ref in refs:
            if ref in graph.nodes and ref not in stage_node_names:
                if ref not in external_inputs:
                    external_inputs.append(ref)

    # Build subgraph nodes in topological order
    sub_nodes: OrderedDict[str, UnifiedNode] = OrderedDict()

    # Add placeholder nodes for external inputs
    for ext in external_inputs:
        # Borrow metadata from source node
        src_meta = graph.nodes[ext].metadata if ext in graph.nodes else NodeMetadata()
        ph = UnifiedNode(
            name=ext,
            op="placeholder",
            target=ext,
            args=[],
            kwargs={},
            metadata=NodeMetadata(
                shape=src_meta.shape,
                dtype=src_meta.dtype,
                device=src_meta.device,
                requires_grad=src_meta.requires_grad,
                stage_id=stage_id,
            ),
        )
        sub_nodes[ext] = ph

    # Copy in topological order (original graph order is already topological)
    for name, node in graph.nodes.items():
        if name in stage_node_names:
            import copy
            sub_nodes[name] = copy.deepcopy(node)

    # Determine stage outputs (nodes used by other stages or global outputs)
    stage_outputs: List[str] = []
    global_output_set = set(graph.output_names)
    for name in stage_node_names:
        if name in global_output_set:
            stage_outputs.append(name)
            continue
        # Is this node used by a node in a different stage?
        for other_name, other_node in graph.nodes.items():
            if other_name in stage_node_names:
                continue
            other_refs = _collect_node_refs(other_node.args) | _collect_node_refs(other_node.kwargs)
            if name in other_refs:
                if name not in stage_outputs:
                    stage_outputs.append(name)
                break

    sub_input_names = [n for n in sub_nodes if sub_nodes[n].op == "placeholder"]

    return UnifiedGraph(
        nodes=sub_nodes,
        input_names=sub_input_names,
        output_names=stage_outputs,
        metadata={
            "source": f"stage_{stage_id}_of_{graph.metadata.get('source', '?')}",
            "stage_id": stage_id,
            "parent_metadata": graph.metadata,
        },
    )


# ---------------------------------------------------------------------------
# Graph comparison / diff
# ---------------------------------------------------------------------------


def compare_graphs(g1: UnifiedGraph, g2: UnifiedGraph) -> Dict[str, Any]:
    """Structurally compare two :class:`UnifiedGraph` objects.

    Args:
        g1: First graph.
        g2: Second graph.

    Returns:
        Dictionary with:

        * ``nodes_only_in_g1`` – node names present in *g1* but not *g2*.
        * ``nodes_only_in_g2`` – node names present in *g2* but not *g1*.
        * ``common_nodes`` – node names present in both.
        * ``nodes_with_different_op`` – common nodes whose ``op`` differs.
        * ``nodes_with_different_target`` – common nodes whose ``target``
          differs.
        * ``nodes_with_different_stage`` – common nodes whose ``stage_id``
          differs.
        * ``is_structurally_equal`` – ``True`` iff the graphs are identical
          up to metadata.
    """
    names1: Set[str] = set(g1.nodes.keys())
    names2: Set[str] = set(g2.nodes.keys())

    only_in_g1 = sorted(names1 - names2)
    only_in_g2 = sorted(names2 - names1)
    common = names1 & names2

    diff_op: List[str] = []
    diff_target: List[str] = []
    diff_stage: List[str] = []

    for name in sorted(common):
        n1, n2 = g1.nodes[name], g2.nodes[name]
        if n1.op != n2.op:
            diff_op.append(name)
        if n1.target != n2.target:
            diff_target.append(name)
        if n1.metadata.stage_id != n2.metadata.stage_id:
            diff_stage.append(name)

    structurally_equal = (
        not only_in_g1 and not only_in_g2 and not diff_op and not diff_target
        and g1.input_names == g2.input_names and g1.output_names == g2.output_names)

    return {
        "nodes_only_in_g1": only_in_g1,
        "nodes_only_in_g2": only_in_g2,
        "common_nodes": sorted(common),
        "nodes_with_different_op": diff_op,
        "nodes_with_different_target": diff_target,
        "nodes_with_different_stage": diff_stage,
        "is_structurally_equal": structurally_equal,
    }


# ---------------------------------------------------------------------------
# Debug helpers
# ---------------------------------------------------------------------------


def print_graph_summary(graph: UnifiedGraph) -> None:
    """Print a compact summary of *graph* using ``logger.info``.

    Args:
        graph: Graph to summarize.
    """
    stats = get_graph_stats(graph)
    lines = [
        f"UnifiedGraph summary",
        f"  total_nodes      : {stats['total_nodes']}",
        f"  inputs           : {stats['num_inputs']}",
        f"  outputs          : {stats['num_outputs']}",
        f"  num_stages       : {stats['num_stages']}",
        f"  cross_stage_edges: {stats['cross_stage_edges']}",
        f"  nodes_with_shape : {stats['nodes_with_shape']}",
        f"  nodes_with_ds_id : {stats['nodes_with_ds_id']}",
        "  op breakdown     :",
    ]
    for op, cnt in sorted(stats["op_counts"].items()):
        lines.append(f"    {op:<20} {cnt}")
    logger.info("\n".join(lines))


def node_to_str(node: UnifiedNode, max_args: int = 80) -> str:
    """Format a single :class:`UnifiedNode` as a one-line string.

    Args:
        node: Node to format.
        max_args: Maximum character length for the args portion.

    Returns:
        Formatted string.
    """
    m = node.metadata
    shape_s = f"[{'x'.join(str(d) for d in m.shape)}]" if m.shape else "?"
    dtype_s = (m.dtype or "?").replace("torch.", "")
    stage_s = f"s{m.stage_id}" if m.stage_id is not None else "s?"
    ds_s = f"ds{m.ds_id}" if m.ds_id is not None else ""

    args_str = _args_to_str(node.args, max_args)
    parts = [f"{stage_s}", f"{node.op}[{node.name}]", f"← ({args_str})", f"{shape_s} {dtype_s}"]
    if ds_s:
        parts.append(ds_s)
    return "  ".join(parts)
