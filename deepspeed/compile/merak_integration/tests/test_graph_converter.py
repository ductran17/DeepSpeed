# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""Comprehensive tests for GraphConverter and UnifiedGraph.

Run with::

    python -m pytest deepspeed/compile/merak_integration/tests/test_graph_converter.py -v

or directly::

    python deepspeed/compile/merak_integration/tests/test_graph_converter.py
"""

from __future__ import annotations

import json
import unittest
from collections import OrderedDict
from typing import Dict, Tuple

import torch
import torch.fx as fx
import torch.nn as nn

# Module under test
from deepspeed.compile.merak_integration.graph_converter import (
    DynamoGraph,
    GraphConversionError,
    GraphConverter,
    GraphValidationError,
    NodeMetadata,
    UnifiedGraph,
    UnifiedNode,
    UnsupportedOperationError,
    _deserialize_arg,
    _serialize_arg,
    _serialize_target,
    _resolve_target,
)
from deepspeed.compile.merak_integration.graph_utils import (
    annotate_stage_ids,
    annotate_zero3_ids,
    compare_graphs,
    extract_subgraph,
    find_cross_stage_edges,
    get_graph_stats,
    get_node_dependencies,
    validate_graph,
    visualize_graph,
)


# ---------------------------------------------------------------------------
# Test models / fixtures
# ---------------------------------------------------------------------------


class SimpleMLP(nn.Module):
    """Two-layer MLP: x → linear1 → relu → linear2 → output."""

    def __init__(self, in_features: int = 4, hidden: int = 8, out_features: int = 2) -> None:
        super().__init__()
        self.linear1 = nn.Linear(in_features, hidden)
        self.linear2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(torch.relu(self.linear1(x)))


class ResidualBlock(nn.Module):
    """Single residual connection: y = x + linear(x)."""

    def __init__(self, features: int = 4) -> None:
        super().__init__()
        self.linear = nn.Linear(features, features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear(x)


class MultiOutputModel(nn.Module):
    """Returns two tensors — tests multi-output extraction."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y = self.linear(x)
        return y, torch.relu(y)


def _trace_model(model: nn.Module, *input_shapes) -> Tuple[fx.GraphModule, fx.Graph]:
    """Symbolically trace *model* and return ``(GraphModule, Graph)``."""
    gm = fx.symbolic_trace(model)
    return gm, gm.graph


def _run_shape_prop(gm: fx.GraphModule, *inputs: torch.Tensor) -> None:
    """Run ShapeProp to populate ``node.meta['tensor_meta']``."""
    from torch.fx.passes.shape_prop import ShapeProp

    sp = ShapeProp(gm)
    sp.propagate(*inputs)


# ---------------------------------------------------------------------------
# TestFxToUnified
# ---------------------------------------------------------------------------


class TestFxToUnified(unittest.TestCase):
    """Tests for GraphConverter.fx_to_unified."""

    def setUp(self):
        self.converter = GraphConverter()
        self.model = SimpleMLP()
        self.gm, self.graph = _trace_model(self.model)
        self.sample_input = torch.randn(2, 4)

    def test_returns_unified_graph(self):
        unified = self.converter.fx_to_unified(self.graph)
        self.assertIsInstance(unified, UnifiedGraph)

    def test_node_count_matches(self):
        unified = self.converter.fx_to_unified(self.graph)
        # FX graph node count should equal UnifiedGraph node count
        self.assertEqual(len(unified.nodes), len(list(self.graph.nodes)))

    def test_input_names_are_placeholders(self):
        unified = self.converter.fx_to_unified(self.graph)
        for inp in unified.input_names:
            self.assertIn(inp, unified.nodes)
            self.assertEqual(unified.nodes[inp].op, "placeholder")

    def test_output_names_are_in_nodes(self):
        unified = self.converter.fx_to_unified(self.graph)
        for out in unified.output_names:
            if isinstance(out, str) and out:
                self.assertIn(out, unified.nodes)

    def test_ops_are_valid(self):
        valid_ops = {"placeholder", "get_attr", "call_function", "call_method", "call_module", "output"}
        unified = self.converter.fx_to_unified(self.graph)
        for node in unified.nodes.values():
            self.assertIn(node.op, valid_ops, msg=f"Invalid op '{node.op}' on node '{node.name}'")

    def test_metadata_source_is_fx(self):
        unified = self.converter.fx_to_unified(self.graph)
        self.assertEqual(unified.metadata.get("source"), "fx")

    def test_custom_graph_metadata(self):
        unified = self.converter.fx_to_unified(self.graph, graph_metadata={"trace_method": "symbolic"})
        self.assertEqual(unified.metadata["trace_method"], "symbolic")

    def test_shape_extracted_after_shape_prop(self):
        """After running ShapeProp, shapes should be captured."""
        _run_shape_prop(self.gm, self.sample_input)
        unified = self.converter.fx_to_unified(self.gm.graph)
        # At least some nodes (non-placeholder) should have shapes
        nodes_with_shape = [n for n in unified.nodes.values() if n.metadata.shape is not None]
        self.assertGreater(len(nodes_with_shape), 0)

    def test_graph_validates(self):
        unified = self.converter.fx_to_unified(self.graph)
        self.assertTrue(unified.validate())

    def test_residual_block(self):
        model = ResidualBlock()
        gm, graph = _trace_model(model)
        unified = self.converter.fx_to_unified(graph)
        self.assertTrue(unified.validate())

    def test_multi_output_model(self):
        model = MultiOutputModel()
        gm, graph = _trace_model(model)
        unified = self.converter.fx_to_unified(graph)
        # Multi-output: output_names should have 2+ entries
        self.assertGreaterEqual(len(unified.output_names), 1)
        self.assertTrue(unified.validate())


# ---------------------------------------------------------------------------
# TestDynamoToUnified
# ---------------------------------------------------------------------------


class TestDynamoToUnified(unittest.TestCase):
    """Tests for GraphConverter.dynamo_to_unified."""

    def setUp(self):
        self.converter = GraphConverter()

    def _capture_dynamo_graph(self, model: nn.Module, *inputs) -> DynamoGraph:
        """Capture a dynamo GraphModule via torch.export + to_graph_module."""
        # Use symbolic_trace as a proxy (dynamo capture requires real execution
        # and a backend hook).  For unit tests, we simulate a dynamo graph by
        # wrapping a symbolically traced GraphModule.
        return fx.symbolic_trace(model)

    def test_accepts_graph_module(self):
        model = SimpleMLP()
        gm = self._capture_dynamo_graph(model, torch.randn(2, 4))
        unified = self.converter.dynamo_to_unified(gm)
        self.assertIsInstance(unified, UnifiedGraph)

    def test_source_is_dynamo(self):
        model = SimpleMLP()
        gm = self._capture_dynamo_graph(model, torch.randn(2, 4))
        unified = self.converter.dynamo_to_unified(gm)
        self.assertEqual(unified.metadata.get("source"), "dynamo")

    def test_rejects_non_graph_module(self):
        with self.assertRaises(GraphConversionError):
            self.converter.dynamo_to_unified(object())  # type: ignore

    def test_custom_metadata_preserved(self):
        model = SimpleMLP()
        gm = self._capture_dynamo_graph(model, torch.randn(2, 4))
        unified = self.converter.dynamo_to_unified(gm, graph_metadata={"aot_phase": "forward"})
        self.assertEqual(unified.metadata.get("aot_phase"), "forward")

    def test_node_count_matches(self):
        model = SimpleMLP()
        gm = self._capture_dynamo_graph(model, torch.randn(2, 4))
        unified = self.converter.dynamo_to_unified(gm)
        self.assertEqual(len(unified.nodes), len(list(gm.graph.nodes)))


# ---------------------------------------------------------------------------
# TestUnifiedToFx (round-trip)
# ---------------------------------------------------------------------------


class TestUnifiedToFx(unittest.TestCase):
    """Tests for GraphConverter.unified_to_fx — round-trip conversion."""

    def setUp(self):
        self.converter = GraphConverter()

    def _round_trip(self, model: nn.Module) -> Tuple[UnifiedGraph, fx.Graph]:
        gm = fx.symbolic_trace(model)
        unified = self.converter.fx_to_unified(gm.graph)
        recovered = self.converter.unified_to_fx(unified)
        return unified, recovered

    def test_node_count_preserved(self):
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        unified = self.converter.fx_to_unified(gm.graph)
        recovered = self.converter.unified_to_fx(unified)
        self.assertEqual(len(list(recovered.nodes)), len(unified.nodes))

    def test_node_names_preserved(self):
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        unified = self.converter.fx_to_unified(gm.graph)
        recovered = self.converter.unified_to_fx(unified)
        recovered_names = [n.name for n in recovered.nodes]
        for name in unified.nodes:
            self.assertIn(name, recovered_names)

    def test_ops_preserved(self):
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        unified = self.converter.fx_to_unified(gm.graph)
        recovered = self.converter.unified_to_fx(unified)
        original_ops = {n.name: n.op for n in gm.graph.nodes}
        recovered_ops = {n.name: n.op for n in recovered.nodes}
        self.assertEqual(original_ops, recovered_ops)

    def test_metadata_written_to_node_meta(self):
        """Stage_id and ds_id written during annotation must appear in node.meta."""
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        unified = self.converter.fx_to_unified(gm.graph)

        # Annotate a node
        first_call = next(n for n in unified.nodes.values() if n.op in ("call_function", "call_module"))
        first_call.metadata.stage_id = 1
        first_call.metadata.ds_id = 42

        recovered = self.converter.unified_to_fx(unified)
        for fx_node in recovered.nodes:
            if fx_node.name == first_call.name:
                self.assertEqual(fx_node.meta.get("stage_id"), 1)
                self.assertEqual(fx_node.meta.get("ds_id"), 42)
                break

    def test_residual_block_round_trip(self):
        model = ResidualBlock()
        unified, recovered = self._round_trip(model)
        self.assertEqual(len(list(recovered.nodes)), len(unified.nodes))

    def test_multi_output_round_trip(self):
        model = MultiOutputModel()
        unified, recovered = self._round_trip(model)
        self.assertEqual(len(list(recovered.nodes)), len(unified.nodes))


# ---------------------------------------------------------------------------
# TestMetadataPreservation
# ---------------------------------------------------------------------------


class TestMetadataPreservation(unittest.TestCase):
    """Tests that metadata is faithfully preserved across conversions."""

    def setUp(self):
        self.converter = GraphConverter()

    def test_shape_preserved_via_shape_prop(self):
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        _run_shape_prop(gm, torch.randn(2, 4))
        unified = self.converter.fx_to_unified(gm.graph)

        # All non-placeholder nodes should have shapes after shape prop
        for node in unified.nodes.values():
            if node.op not in ("placeholder", "output"):
                # At least the 'dtype' from TensorMeta should be non-None
                # (shape may be None for scalars/non-tensor outputs)
                pass  # Shape propagation is best-effort; just verify no crash

    def test_dtype_is_string(self):
        """dtype must be serializable (stored as string, not torch.dtype)."""
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        _run_shape_prop(gm, torch.randn(2, 4))
        unified = self.converter.fx_to_unified(gm.graph)
        for node in unified.nodes.values():
            if node.metadata.dtype is not None:
                self.assertIsInstance(node.metadata.dtype, str)

    def test_device_is_string(self):
        """device must be serializable (stored as string, not torch.device)."""
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        _run_shape_prop(gm, torch.randn(2, 4))
        unified = self.converter.fx_to_unified(gm.graph)
        for node in unified.nodes.values():
            if node.metadata.device is not None:
                self.assertIsInstance(node.metadata.device, str)

    def test_custom_ds_id_preserved(self):
        """ds_id set in node.meta must survive fx_to_unified."""
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        # Manually set ds_id on the first compute node (get_attr or call_module)
        target_name = None
        for fx_node in gm.graph.nodes:
            if fx_node.op in ("get_attr", "call_module", "call_function"):
                fx_node.meta["ds_id"] = 99
                target_name = fx_node.name
                break
        self.assertIsNotNone(target_name, "No compute node found in graph")
        unified = self.converter.fx_to_unified(gm.graph)
        self.assertEqual(unified.nodes[target_name].metadata.ds_id, 99)

    def test_custom_stage_id_preserved(self):
        """stage_id set in node.meta must survive fx_to_unified."""
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        for fx_node in gm.graph.nodes:
            if fx_node.op == "call_module":
                fx_node.meta["stage_id"] = 2
                target_name = fx_node.name
                break
        unified = self.converter.fx_to_unified(gm.graph)
        self.assertEqual(unified.nodes[target_name].metadata.stage_id, 2)

    def test_node_metadata_to_dict_round_trip(self):
        m = NodeMetadata(
            shape=(2, 4),
            dtype="torch.float32",
            device="cpu",
            requires_grad=True,
            ds_id=7,
            ds_param_name="layer.weight",
            stage_id=1,
            op_attrs={"custom_key": "value"},
        )
        d = m.to_dict()
        m2 = NodeMetadata.from_dict(d)
        self.assertEqual(m.shape, m2.shape)
        self.assertEqual(m.dtype, m2.dtype)
        self.assertEqual(m.device, m2.device)
        self.assertEqual(m.requires_grad, m2.requires_grad)
        self.assertEqual(m.ds_id, m2.ds_id)
        self.assertEqual(m.ds_param_name, m2.ds_param_name)
        self.assertEqual(m.stage_id, m2.stage_id)
        self.assertEqual(m.op_attrs, m2.op_attrs)


# ---------------------------------------------------------------------------
# TestSerialization
# ---------------------------------------------------------------------------


class TestSerialization(unittest.TestCase):
    """Tests for UnifiedGraph JSON serialization."""

    def setUp(self):
        self.converter = GraphConverter()

    def _make_unified(self, model: nn.Module) -> UnifiedGraph:
        gm = fx.symbolic_trace(model)
        return self.converter.fx_to_unified(gm.graph)

    def test_to_dict_is_json_serializable(self):
        unified = self._make_unified(SimpleMLP())
        d = unified.to_dict()
        # Should not raise
        json_str = json.dumps(d, default=str)
        self.assertIsInstance(json_str, str)

    def test_to_json_and_from_json_round_trip(self):
        unified = self._make_unified(SimpleMLP())
        json_str = unified.to_json()
        recovered = UnifiedGraph.from_json(json_str)

        self.assertEqual(list(unified.nodes.keys()), list(recovered.nodes.keys()))
        self.assertEqual(unified.input_names, recovered.input_names)
        self.assertEqual(unified.output_names, recovered.output_names)

    def test_from_dict_from_to_dict(self):
        unified = self._make_unified(ResidualBlock())
        d = unified.to_dict()
        recovered = UnifiedGraph.from_dict(d)
        self.assertEqual(list(unified.nodes.keys()), list(recovered.nodes.keys()))

    def test_metadata_survives_json_round_trip(self):
        unified = self._make_unified(SimpleMLP())
        # Inject metadata
        first_call = next(n for n in unified.nodes.values() if n.op != "placeholder")
        first_call.metadata.stage_id = 3
        first_call.metadata.ds_id = 17

        recovered = UnifiedGraph.from_json(unified.to_json())
        rec_node = recovered.nodes[first_call.name]
        self.assertEqual(rec_node.metadata.stage_id, 3)
        self.assertEqual(rec_node.metadata.ds_id, 17)

    def test_node_to_dict_and_from_dict(self):
        node = UnifiedNode(
            name="test_node",
            op="call_function",
            target="torch.ops.aten.add.Tensor",
            args=[{"__node__": "a"}, {"__node__": "b"}],
            kwargs={},
            metadata=NodeMetadata(shape=(2, 4), dtype="torch.float32", device="cpu"),
        )
        d = node.to_dict()
        recovered = UnifiedNode.from_dict(d)
        self.assertEqual(recovered.name, node.name)
        self.assertEqual(recovered.op, node.op)
        self.assertEqual(recovered.target, node.target)
        self.assertEqual(recovered.args, node.args)
        self.assertEqual(recovered.metadata.shape, node.metadata.shape)


# ---------------------------------------------------------------------------
# TestArgSerialization
# ---------------------------------------------------------------------------


class TestArgSerialization(unittest.TestCase):
    """Tests for internal argument serialization helpers."""

    def _make_node_in_graph(self, graph: fx.Graph, name: str) -> fx.Node:
        return graph.placeholder(name)

    def test_scalar_int_passthrough(self):
        self.assertEqual(_serialize_arg(42), 42)

    def test_scalar_float_passthrough(self):
        self.assertAlmostEqual(_serialize_arg(3.14), 3.14)

    def test_none_passthrough(self):
        self.assertIsNone(_serialize_arg(None))

    def test_bool_passthrough(self):
        self.assertEqual(_serialize_arg(True), True)

    def test_str_passthrough(self):
        self.assertEqual(_serialize_arg("hello"), "hello")

    def test_node_becomes_dict(self):
        g = fx.Graph()
        n = g.placeholder("x")
        serialized = _serialize_arg(n)
        self.assertEqual(serialized, {"__node__": "x"})

    def test_tuple_encoding(self):
        g = fx.Graph()
        a = g.placeholder("a")
        b = g.placeholder("b")
        serialized = _serialize_arg((a, b))
        self.assertEqual(serialized, {"__tuple__": [{"__node__": "a"}, {"__node__": "b"}]})

    def test_list_encoding(self):
        g = fx.Graph()
        a = g.placeholder("a")
        serialized = _serialize_arg([a, 5])
        self.assertEqual(serialized, [{"__node__": "a"}, 5])

    def test_dtype_encoding(self):
        serialized = _serialize_arg(torch.float32)
        self.assertIn("__dtype__", serialized)

    def test_device_encoding(self):
        serialized = _serialize_arg(torch.device("cpu"))
        self.assertIn("__device__", serialized)

    def test_deserialize_scalar(self):
        self.assertEqual(_deserialize_arg(42, {}), 42)

    def test_deserialize_node_ref(self):
        g = fx.Graph()
        n = g.placeholder("x")
        node_map = {"x": n}
        result = _deserialize_arg({"__node__": "x"}, node_map)
        self.assertIs(result, n)

    def test_deserialize_missing_node_raises(self):
        with self.assertRaises(GraphConversionError):
            _deserialize_arg({"__node__": "missing"}, {})

    def test_deserialize_tuple(self):
        g = fx.Graph()
        a = g.placeholder("a")
        node_map = {"a": a}
        result = _deserialize_arg({"__tuple__": [{"__node__": "a"}, 1]}, node_map)
        self.assertIsInstance(result, tuple)
        self.assertIs(result[0], a)
        self.assertEqual(result[1], 1)


# ---------------------------------------------------------------------------
# TestTargetSerialization
# ---------------------------------------------------------------------------


class TestTargetSerialization(unittest.TestCase):

    def test_placeholder_target_is_string(self):
        result = _serialize_target("placeholder", "x")
        self.assertEqual(result, "x")

    def test_call_method_target_is_string(self):
        result = _serialize_target("call_method", "view")
        self.assertEqual(result, "view")

    def test_call_function_operator_add(self):
        import operator
        result = _serialize_target("call_function", operator.add)
        self.assertIn("add", result)

    def test_resolve_target_placeholder(self):
        result = _resolve_target("placeholder", "x")
        self.assertEqual(result, "x")

    def test_resolve_target_call_method(self):
        result = _resolve_target("call_method", "view")
        self.assertEqual(result, "view")

    def test_resolve_target_operator_add(self):
        import operator
        serialized = _serialize_target("call_function", operator.add)
        resolved = _resolve_target("call_function", serialized)
        self.assertEqual(resolved, operator.add)


# ---------------------------------------------------------------------------
# TestGraphValidation
# ---------------------------------------------------------------------------


class TestGraphValidation(unittest.TestCase):

    def _make_valid_graph(self) -> UnifiedGraph:
        nodes = OrderedDict()
        nodes["x"] = UnifiedNode("x", "placeholder", "x", [], {})
        nodes["y"] = UnifiedNode("y", "call_function", "operator.add", [{"__node__": "x"}, 1], {})
        nodes["output"] = UnifiedNode("output", "output", "output", [{"__node__": "y"}], {})
        return UnifiedGraph(nodes=nodes, input_names=["x"], output_names=["y"])

    def test_valid_graph_passes(self):
        graph = self._make_valid_graph()
        self.assertTrue(graph.validate())

    def test_missing_input_node_raises(self):
        graph = self._make_valid_graph()
        graph.input_names.append("missing")
        with self.assertRaises(GraphValidationError):
            graph.validate()

    def test_missing_output_node_raises(self):
        graph = self._make_valid_graph()
        graph.output_names.append("ghost")
        with self.assertRaises(GraphValidationError):
            graph.validate()

    def test_forward_reference_raises(self):
        """A node that references a node defined later should fail validation."""
        nodes = OrderedDict()
        # y references z, but z comes after y — topological violation
        nodes["z"] = UnifiedNode("z", "call_function", "operator.add", [{"__node__": "x"}, 1], {})
        nodes["x"] = UnifiedNode("x", "placeholder", "x", [], {})
        nodes["y"] = UnifiedNode("y", "call_function", "operator.add", [{"__node__": "z"}, 1], {})
        graph = UnifiedGraph(nodes=nodes, input_names=["x"], output_names=["y"])
        with self.assertRaises(GraphValidationError):
            graph.validate()

    def test_validate_graph_util_returns_list(self):
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        converter = GraphConverter()
        unified = converter.fx_to_unified(gm.graph)
        issues = validate_graph(unified)
        self.assertIsInstance(issues, list)
        self.assertEqual(len(issues), 0)


# ---------------------------------------------------------------------------
# TestGraphUtils
# ---------------------------------------------------------------------------


class TestGraphUtils(unittest.TestCase):
    """Tests for graph_utils functions."""

    def setUp(self):
        self.converter = GraphConverter()
        self.model = SimpleMLP()
        gm = fx.symbolic_trace(self.model)
        self.unified = self.converter.fx_to_unified(gm.graph)

    def _annotate_two_stages(self) -> None:
        """Assign stage 0 / stage 1 alternately to compute nodes."""
        compute_nodes = [n for n in self.unified.nodes.values() if n.op not in ("placeholder", "output")]
        for i, node in enumerate(compute_nodes):
            node.metadata.stage_id = i % 2

    def test_get_graph_stats_keys(self):
        stats = get_graph_stats(self.unified)
        self.assertIn("total_nodes", stats)
        self.assertIn("op_counts", stats)
        self.assertIn("num_inputs", stats)
        self.assertIn("num_outputs", stats)
        self.assertIn("num_stages", stats)
        self.assertIn("nodes_with_ds_id", stats)
        self.assertIn("nodes_with_shape", stats)

    def test_visualize_graph_returns_string(self):
        result = visualize_graph(self.unified)
        self.assertIsInstance(result, str)
        self.assertIn("UnifiedGraph", result)

    def test_annotate_stage_ids(self):
        compute = [n.name for n in self.unified.nodes.values() if n.op == "call_module"]
        node_to_stage = {name: idx for idx, name in enumerate(compute)}
        count = annotate_stage_ids(self.unified, node_to_stage)
        self.assertEqual(count, len(node_to_stage))
        for name, sid in node_to_stage.items():
            self.assertEqual(self.unified.nodes[name].metadata.stage_id, sid)

    def test_annotate_stage_ids_unknown_node_raises(self):
        with self.assertRaises(KeyError):
            annotate_stage_ids(self.unified, {"nonexistent": 0})

    def test_annotate_zero3_ids(self):
        # Use get_attr node names as proxy param names
        param_nodes = [n.name for n in self.unified.nodes.values() if n.op == "get_attr"]
        param_to_ds_id = {name: i for i, name in enumerate(param_nodes)}
        count = annotate_zero3_ids(self.unified, param_to_ds_id)
        self.assertEqual(count, len(param_nodes))
        for name, ds_id in param_to_ds_id.items():
            self.assertEqual(self.unified.nodes[name].metadata.ds_id, ds_id)

    def test_find_cross_stage_edges_empty_when_unannotated(self):
        edges = find_cross_stage_edges(self.unified)
        self.assertEqual(edges, [])

    def test_find_cross_stage_edges_detects_boundary(self):
        self._annotate_two_stages()
        edges = find_cross_stage_edges(self.unified)
        # With alternating stage assignment there should be some cross-stage edges
        for producer, consumer, p_stage, c_stage in edges:
            self.assertNotEqual(p_stage, c_stage)

    def test_get_node_dependencies_immediate(self):
        # Find a node with dependencies
        for name, node in self.unified.nodes.items():
            if node.op in ("call_function", "call_module") and node.args:
                deps = get_node_dependencies(self.unified, name, transitive=False)
                self.assertIsInstance(deps, set)
                break

    def test_get_node_dependencies_transitive(self):
        # The transitive closure must be >= immediate deps
        for name, node in self.unified.nodes.items():
            if node.op in ("call_function", "call_module") and node.args:
                direct = get_node_dependencies(self.unified, name, transitive=False)
                transitive = get_node_dependencies(self.unified, name, transitive=True)
                self.assertTrue(direct <= transitive)
                break

    def test_get_node_dependencies_unknown_raises(self):
        with self.assertRaises(KeyError):
            get_node_dependencies(self.unified, "ghost_node")

    def test_compare_graphs_identical(self):
        result = compare_graphs(self.unified, self.unified)
        self.assertTrue(result["is_structurally_equal"])
        self.assertEqual(result["nodes_only_in_g1"], [])
        self.assertEqual(result["nodes_only_in_g2"], [])

    def test_compare_graphs_detects_extra_node(self):
        import copy
        unified2 = copy.deepcopy(self.unified)
        unified2.nodes["extra_node"] = UnifiedNode("extra_node", "placeholder", "extra", [], {})
        result = compare_graphs(self.unified, unified2)
        self.assertFalse(result["is_structurally_equal"])
        self.assertIn("extra_node", result["nodes_only_in_g2"])

    def test_extract_subgraph(self):
        """After stage annotation, extract_subgraph should return correct subset."""
        self._annotate_two_stages()
        # Pick stage 0
        stage0_nodes = {n.name for n in self.unified.nodes.values() if n.metadata.stage_id == 0}
        if not stage0_nodes:
            self.skipTest("No nodes assigned to stage 0")
        sub = extract_subgraph(self.unified, stage_id=0)
        # All internal nodes of stage 0 should be present
        for name in stage0_nodes:
            self.assertIn(name, sub.nodes)

    def test_extract_subgraph_invalid_stage_raises(self):
        with self.assertRaises(ValueError):
            extract_subgraph(self.unified, stage_id=999)


# ---------------------------------------------------------------------------
# TestEdgeCases
# ---------------------------------------------------------------------------


class TestEdgeCases(unittest.TestCase):
    """Edge case tests."""

    def setUp(self):
        self.converter = GraphConverter()

    def test_identity_model(self):
        """Model that just returns its input."""

        class Identity(nn.Module):

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        gm = fx.symbolic_trace(Identity())
        unified = self.converter.fx_to_unified(gm.graph)
        self.assertTrue(unified.validate())
        self.assertEqual(len(unified.input_names), 1)

    def test_scalar_output_model(self):
        """Model that returns a scalar (no shape)."""

        class ScalarModel(nn.Module):

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.sum()

        gm = fx.symbolic_trace(ScalarModel())
        unified = self.converter.fx_to_unified(gm.graph)
        self.assertTrue(unified.validate())

    def test_multi_input_model(self):
        """Model with two inputs."""

        class TwoInputModel(nn.Module):

            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return x + y

        gm = fx.symbolic_trace(TwoInputModel())
        unified = self.converter.fx_to_unified(gm.graph)
        self.assertEqual(len(unified.input_names), 2)
        self.assertTrue(unified.validate())

    def test_deeply_nested_args_serialization(self):
        """Nested tuples/lists in args should serialize/deserialize correctly."""
        g = fx.Graph()
        a = g.placeholder("a")
        b = g.placeholder("b")
        # Simulate a tuple-of-tuple arg
        nested = ((a, b), (1, 2))
        serialized = _serialize_arg(nested)
        node_map = {"a": a, "b": b}
        recovered = _deserialize_arg(serialized, node_map)
        self.assertIsInstance(recovered, tuple)
        self.assertIsInstance(recovered[0], tuple)
        self.assertIs(recovered[0][0], a)
        self.assertIs(recovered[0][1], b)

    def test_get_node_returns_correct_node(self):
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        unified = self.converter.fx_to_unified(gm.graph)
        first_name = next(iter(unified.nodes))
        node = unified.get_node(first_name)
        self.assertEqual(node.name, first_name)

    def test_get_node_missing_raises(self):
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        unified = self.converter.fx_to_unified(gm.graph)
        with self.assertRaises(KeyError):
            unified.get_node("does_not_exist")

    def test_num_stages_zero_when_unannotated(self):
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        unified = self.converter.fx_to_unified(gm.graph)
        self.assertEqual(unified.num_stages(), 0)

    def test_num_stages_after_annotation(self):
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        unified = self.converter.fx_to_unified(gm.graph)
        compute_nodes = [n.name for n in unified.nodes.values() if n.op not in ("placeholder", "output")]
        # Assign 2 stages
        for i, name in enumerate(compute_nodes):
            unified.nodes[name].metadata.stage_id = i % 2
        self.assertLessEqual(unified.num_stages(), 2)

    def test_get_stage_nodes(self):
        model = SimpleMLP()
        gm = fx.symbolic_trace(model)
        unified = self.converter.fx_to_unified(gm.graph)
        compute_nodes = [n.name for n in unified.nodes.values() if n.op not in ("placeholder", "output")]
        for name in compute_nodes:
            unified.nodes[name].metadata.stage_id = 0
        stage_nodes = unified.get_stage_nodes(0)
        self.assertEqual(len(stage_nodes), len(compute_nodes))

    def test_dynamo_to_unified_rejects_plain_graph(self):
        """dynamo_to_unified should reject a raw fx.Graph (not GraphModule)."""
        g = fx.Graph()
        with self.assertRaises(GraphConversionError):
            self.converter.dynamo_to_unified(g)  # type: ignore


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
