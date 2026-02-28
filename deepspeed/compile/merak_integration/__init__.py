# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""Merak integration layer for DeepCompile auto-pipeline training.

This package bridges Merak's ``torch.fx``-based graph partitioning with
DeepCompile's ``torch.dynamo`` compilation backend, enabling automatic
pipeline-parallel training with per-stage ZeRO-3 optimization.

Key modules:

* :mod:`~deepspeed.compile.merak_integration.graph_converter` — converts
  between ``torch.fx.Graph``, dynamo-captured ``GraphModule``, and the shared
  :class:`~deepspeed.compile.merak_integration.graph_converter.UnifiedGraph`
  representation.
* :mod:`~deepspeed.compile.merak_integration.graph_utils` — annotation,
  validation, visualization, and analysis helpers.
"""

from .graph_converter import (
    DynamoGraph,
    GraphConversionError,
    GraphConverter,
    GraphValidationError,
    NodeMetadata,
    UnifiedGraph,
    UnifiedNode,
    UnsupportedOperationError,
)
from .graph_utils import (
    annotate_stage_ids,
    annotate_zero3_ids,
    compare_graphs,
    extract_subgraph,
    find_cross_stage_edges,
    get_graph_stats,
    get_node_dependencies,
    print_graph_summary,
    validate_graph,
    visualize_graph,
)

__all__ = [
    # graph_converter
    "DynamoGraph",
    "GraphConversionError",
    "GraphConverter",
    "GraphValidationError",
    "NodeMetadata",
    "UnifiedGraph",
    "UnifiedNode",
    "UnsupportedOperationError",
    # graph_utils
    "annotate_stage_ids",
    "annotate_zero3_ids",
    "compare_graphs",
    "extract_subgraph",
    "find_cross_stage_edges",
    "get_graph_stats",
    "get_node_dependencies",
    "print_graph_summary",
    "validate_graph",
    "visualize_graph",
]
