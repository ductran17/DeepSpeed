# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""Graph conversion layer between torch.fx and torch.dynamo representations.

This module provides the :class:`GraphConverter` which converts between
``torch.fx.Graph`` (produced by Merak's symbolic tracer) and dynamo-captured
graphs (produced by DeepCompile's AOT-autograd backend) through a shared
:class:`UnifiedGraph` intermediate representation.

The :class:`UnifiedGraph` carries not only the computational graph topology
but also the per-node metadata required by the DeepCompile + Merak pipeline
integration:

* **Shape / dtype / device** – extracted from ``node.meta['val']``
  (FakeTensor) or ``node.meta['tensor_meta']``.
* **ZeRO-3 parameter identity** – ``ds_id`` / ``ds_param_name`` written by
  :mod:`deepspeed.compile.merak_integration.graph_utils.annotate_zero3_ids`.
* **Pipeline stage assignment** – ``stage_id`` written by
  :func:`~deepspeed.compile.merak_integration.graph_utils.annotate_stage_ids`.

Usage example::

    from deepspeed.compile.merak_integration.graph_converter import (
        GraphConverter, UnifiedGraph
    )
    import torch
    import torch.nn as nn
    import torch.fx as fx

    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    tracer = fx.symbolic_trace(model)

    converter = GraphConverter()
    unified = converter.fx_to_unified(tracer.graph)
    unified.validate()

    # Annotate with pipeline stage info, then round-trip back to fx
    for node in unified.nodes.values():
        node.metadata.stage_id = 0
    recovered_graph = converter.unified_to_fx(unified)
"""

from __future__ import annotations

import importlib
import json
import logging
import operator
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.fx as fx
from torch.fx import Graph, GraphModule, Node

from deepspeed.utils import logger

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

#: A dynamo-captured graph is surfaced to the backend as a ``GraphModule``
#: (AOT-autograd forward / backward function).  We alias the type here so
#: call-sites communicate intent explicitly.
DynamoGraph = GraphModule


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------


class GraphConversionError(Exception):
    """Base exception for graph conversion failures."""


class UnsupportedOperationError(GraphConversionError):
    """Raised when an unsupported FX operation is encountered during conversion."""


class GraphValidationError(GraphConversionError):
    """Raised when a :class:`UnifiedGraph` fails internal consistency checks."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class NodeMetadata:
    """Per-node metadata preserved across graph format conversions.

    Attributes:
        shape: Tensor output shape (``None`` for non-tensor nodes).
        dtype: Tensor dtype as a string (e.g. ``"torch.float32"``).
        device: Tensor device as a string (e.g. ``"cuda:0"``).
        requires_grad: Whether the output tensor requires gradient.
        ds_id: DeepSpeed ZeRO-3 parameter ID (``None`` for non-parameter nodes).
        ds_param_name: Human-readable DeepSpeed parameter name.
        stage_id: Pipeline stage assignment (``None`` until annotated).
        op_attrs: Additional operator-specific attributes (e.g. ``kernel_size``
            for convolutions).
    """

    shape: Optional[Tuple[int, ...]] = None
    dtype: Optional[str] = None
    device: Optional[str] = None
    requires_grad: bool = False
    ds_id: Optional[int] = None
    ds_param_name: Optional[str] = None
    stage_id: Optional[int] = None
    op_attrs: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible dictionary."""
        return {
            "shape": list(self.shape) if self.shape is not None else None,
            "dtype": self.dtype,
            "device": self.device,
            "requires_grad": self.requires_grad,
            "ds_id": self.ds_id,
            "ds_param_name": self.ds_param_name,
            "stage_id": self.stage_id,
            "op_attrs": self.op_attrs,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NodeMetadata":
        """Deserialize from a dict produced by :meth:`to_dict`."""
        shape_raw = data.get("shape")
        return cls(
            shape=tuple(shape_raw) if shape_raw is not None else None,
            dtype=data.get("dtype"),
            device=data.get("device"),
            requires_grad=bool(data.get("requires_grad", False)),
            ds_id=data.get("ds_id"),
            ds_param_name=data.get("ds_param_name"),
            stage_id=data.get("stage_id"),
            op_attrs=data.get("op_attrs", {}),
        )


@dataclass
class UnifiedNode:
    """A single node in the :class:`UnifiedGraph`.

    Attributes:
        name: Unique string identifier (matches the original ``Node.name``).
        op: FX operation kind — one of ``"placeholder"``, ``"get_attr"``,
            ``"call_function"``, ``"call_method"``, ``"call_module"``,
            ``"output"``.
        target: Serialized string representation of the node target.  For
            ``call_function`` nodes this is the fully-qualified name of the
            callable (e.g. ``"torch.ops.aten.add.Tensor"``); for
            ``call_module`` it is the dotted sub-module path.
        args: Positional arguments.  Node references are stored as
            ``{"__node__": "<name>"}`` dicts; tuples as
            ``{"__tuple__": [...]}``.  Literals (int, float, bool, str,
            None) are stored directly.
        kwargs: Keyword arguments using the same encoding as *args*.
        metadata: Per-node metadata (shape, dtype, ZeRO-3, pipeline stage).
    """

    name: str
    op: str
    target: str
    args: List[Any]
    kwargs: Dict[str, Any]
    metadata: NodeMetadata = field(default_factory=NodeMetadata)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "op": self.op,
            "target": self.target,
            "args": self.args,
            "kwargs": self.kwargs,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UnifiedNode":
        """Deserialize from a dict produced by :meth:`to_dict`."""
        return cls(
            name=data["name"],
            op=data["op"],
            target=data["target"],
            args=data["args"],
            kwargs=data["kwargs"],
            metadata=NodeMetadata.from_dict(data.get("metadata", {})),
        )


@dataclass
class UnifiedGraph:
    """Unified graph representation bridging ``torch.fx`` and ``torch.dynamo``.

    This data structure stores the computational graph in a format that:

    * is independent of the tracing backend (symbolic FX vs. dynamo/AOT),
    * preserves all metadata needed for DeepCompile + Merak integration
      (shapes, dtypes, ZeRO-3 parameter IDs, pipeline stage assignments),
    * supports JSON serialization / deserialization for persistence and IPC.

    Attributes:
        nodes: Ordered mapping from node name to :class:`UnifiedNode`.
            Insertion order matches the topological execution order.
        input_names: Names of ``placeholder`` nodes (graph inputs).
        output_names: Names of nodes whose values form the graph output
            (in order).  May be empty if the output node returns ``None``.
        metadata: Graph-level annotations (e.g. ``trace_method``,
            ``num_stages``, ``ds_zero_stage``).
    """

    nodes: "OrderedDict[str, UnifiedNode]" = field(default_factory=OrderedDict)
    input_names: List[str] = field(default_factory=list)
    output_names: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_node(self, name: str) -> UnifiedNode:
        """Return the node with the given name.

        Args:
            name: Node identifier.

        Returns:
            The :class:`UnifiedNode`.

        Raises:
            KeyError: If no node with *name* exists.
        """
        if name not in self.nodes:
            raise KeyError(f"Node '{name}' not found in UnifiedGraph")
        return self.nodes[name]

    def get_stage_nodes(self, stage_id: int) -> List[UnifiedNode]:
        """Return all nodes assigned to *stage_id*.

        Args:
            stage_id: Pipeline stage index.

        Returns:
            List of :class:`UnifiedNode` objects in execution order.
        """
        return [n for n in self.nodes.values() if n.metadata.stage_id == stage_id]

    def num_stages(self) -> int:
        """Return the number of distinct pipeline stages in the graph."""
        ids = {n.metadata.stage_id for n in self.nodes.values() if n.metadata.stage_id is not None}
        return len(ids)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> bool:
        """Check internal consistency of the graph.

        Verifies that:

        1. All ``input_names`` are present in ``nodes``.
        2. All ``output_names`` (that are strings) reference existing nodes.
        3. No node references a predecessor that has not yet been defined
           (i.e. topological order is preserved).

        Returns:
            ``True`` if the graph is valid.

        Raises:
            GraphValidationError: On the first detected inconsistency.
        """
        # 1. Inputs must be registered nodes
        for inp in self.input_names:
            if inp not in self.nodes:
                raise GraphValidationError(f"Input node '{inp}' not found in nodes dict")

        # 2. Outputs must reference existing nodes
        for out in self.output_names:
            if isinstance(out, str) and out and out not in self.nodes:
                raise GraphValidationError(f"Output '{out}' not found in nodes dict")

        # 3. Topological ordering (args of each node reference only earlier nodes)
        defined: set = set()
        for name, node in self.nodes.items():
            refs = _collect_node_refs(node.args) | _collect_node_refs(node.kwargs)
            for ref in refs:
                if ref in self.nodes and ref not in defined:
                    raise GraphValidationError(
                        f"Node '{name}' references '{ref}' before it is defined — "
                        "topological order violated")
            defined.add(name)

        return True

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible dictionary."""
        return {
            "nodes": {k: v.to_dict()
                      for k, v in self.nodes.items()},
            "input_names": self.input_names,
            "output_names": self.output_names,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a JSON string.

        Args:
            indent: JSON indentation level (default 2).

        Returns:
            JSON-encoded string.
        """
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UnifiedGraph":
        """Deserialize from a dict produced by :meth:`to_dict`.

        Args:
            data: Dictionary with ``nodes``, ``input_names``,
                ``output_names``, and ``metadata`` keys.

        Returns:
            Reconstructed :class:`UnifiedGraph`.
        """
        nodes: OrderedDict[str, UnifiedNode] = OrderedDict()
        for k, v in data.get("nodes", {}).items():
            nodes[k] = UnifiedNode.from_dict(v)
        return cls(
            nodes=nodes,
            input_names=data.get("input_names", []),
            output_names=data.get("output_names", []),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def from_json(cls, json_str: str) -> "UnifiedGraph":
        """Deserialize from a JSON string produced by :meth:`to_json`.

        Args:
            json_str: JSON-encoded graph.

        Returns:
            Reconstructed :class:`UnifiedGraph`.
        """
        return cls.from_dict(json.loads(json_str))


# ---------------------------------------------------------------------------
# Internal serialization helpers
# ---------------------------------------------------------------------------


def _collect_node_refs(obj: Any) -> set:
    """Recursively collect all ``{"__node__": name}`` references in *obj*.

    Args:
        obj: Serialized arg or kwarg value (may be nested list / dict).

    Returns:
        Set of referenced node names.
    """
    refs: set = set()
    if isinstance(obj, dict):
        if "__node__" in obj:
            refs.add(obj["__node__"])
        elif "__tuple__" in obj:
            for item in obj["__tuple__"]:
                refs |= _collect_node_refs(item)
        else:
            for v in obj.values():
                refs |= _collect_node_refs(v)
    elif isinstance(obj, list):
        for item in obj:
            refs |= _collect_node_refs(item)
    return refs


def _serialize_arg(arg: Any) -> Any:
    """Recursively serialize an FX node argument to a JSON-safe value.

    Node references are encoded as ``{"__node__": "<name>"}``.
    Python tuples are encoded as ``{"__tuple__": [...]}``.
    Non-serializable objects are represented by ``{"__repr__": "<repr>"}``.

    Args:
        arg: A single FX node argument (may be Node, tuple, list, dict,
            or a scalar literal).

    Returns:
        JSON-serializable encoding of *arg*.
    """
    if isinstance(arg, fx.Node):
        return {"__node__": arg.name}
    if isinstance(arg, tuple):
        return {"__tuple__": [_serialize_arg(a) for a in arg]}
    if isinstance(arg, list):
        return [_serialize_arg(a) for a in arg]
    if isinstance(arg, dict):
        return {k: _serialize_arg(v) for k, v in arg.items()}
    if isinstance(arg, (int, float, bool, str, type(None))):
        return arg
    if isinstance(arg, torch.dtype):
        return {"__dtype__": str(arg)}
    if isinstance(arg, torch.device):
        return {"__device__": str(arg)}
    if isinstance(arg, torch.memory_format):
        return {"__memory_format__": str(arg)}
    if isinstance(arg, torch.layout):
        return {"__layout__": str(arg)}
    # Fallback: store repr for human readability
    return {"__repr__": repr(arg)}


def _deserialize_arg(arg: Any, node_map: Dict[str, fx.Node]) -> Any:
    """Inverse of :func:`_serialize_arg`.

    Args:
        arg: Serialized argument value.
        node_map: Mapping from node name to ``fx.Node`` in the target graph.

    Returns:
        Reconstructed Python value with ``fx.Node`` references resolved.

    Raises:
        GraphConversionError: If a referenced node name is not in *node_map*.
    """
    if isinstance(arg, dict):
        if "__node__" in arg:
            name = arg["__node__"]
            if name not in node_map:
                raise GraphConversionError(f"Cannot resolve node reference '{name}' during reconstruction")
            return node_map[name]
        if "__tuple__" in arg:
            return tuple(_deserialize_arg(a, node_map) for a in arg["__tuple__"])
        if "__dtype__" in arg:
            return getattr(torch, arg["__dtype__"].split(".")[-1], None) or arg["__dtype__"]
        if "__device__" in arg:
            return torch.device(arg["__device__"])
        if "__memory_format__" in arg:
            # Best-effort: return None if not resolvable
            return None
        if "__layout__" in arg:
            return None
        if "__repr__" in arg:
            # Cannot reconstruct; return the repr string as a sentinel
            return arg["__repr__"]
        return {k: _deserialize_arg(v, node_map) for k, v in arg.items()}
    if isinstance(arg, list):
        return [_deserialize_arg(a, node_map) for a in arg]
    return arg


def _serialize_target(op: str, target: Any) -> str:
    """Serialize an FX node target to a string.

    Args:
        op: FX operation kind (e.g. ``"call_function"``).
        target: The target to serialize.

    Returns:
        String representation of *target*.
    """
    if op == "call_function":
        # torch.ops overload (most common in dynamo/inductor graphs)
        if hasattr(target, "overloadpacket"):
            ns = str(target.overloadpacket).lstrip("<").rstrip(">")
            overload = target._overloadname if hasattr(target, "_overloadname") else ""
            qual = str(target)
            # str(torch.ops.aten.add.Tensor) → 'aten.add.Tensor'
            # Prepend torch.ops. for clarity
            if not qual.startswith("torch.ops."):
                qual = f"torch.ops.{qual}"
            return qual
        # Regular Python callable
        mod = getattr(target, "__module__", None) or ""
        qualname = getattr(target, "__qualname__", None) or getattr(target, "__name__", str(target))
        if mod:
            return f"{mod}.{qualname}"
        return qualname
    # placeholder, get_attr, call_method, call_module, output — target is already a str
    return str(target)


def _resolve_target(op: str, target_str: str) -> Any:
    """Resolve a serialized target string back to a Python object.

    Args:
        op: FX operation kind.
        target_str: Serialized target from :func:`_serialize_target`.

    Returns:
        * For ``call_function``: the callable object (or *target_str* on
          failure).
        * For all other ops: *target_str* unchanged.
    """
    if op != "call_function":
        return target_str

    # ── torch.ops lookup (aten / prims / custom ops) ──────────────────
    if target_str.startswith("torch.ops."):
        parts = target_str[len("torch.ops."):].split(".")
        try:
            ref = torch.ops
            for part in parts:
                ref = getattr(ref, part)
            return ref
        except AttributeError:
            pass

    # ── torch top-level / nested attribute lookup ──────────────────────
    # Handles cases like "torch._VariableFunctionsClass.relu" where the
    # private class is not importable but torch.relu IS accessible.
    if target_str.startswith("torch."):
        parts = target_str[len("torch."):].split(".")
        # 1. Try exact nested path (e.g. torch.nn.functional.relu)
        try:
            ref: Any = torch
            for part in parts:
                ref = getattr(ref, part)
            return ref
        except AttributeError:
            pass
        # 2. Fallback: try the leaf name directly on torch (e.g. torch.relu)
        try:
            return getattr(torch, parts[-1])
        except AttributeError:
            pass

    # ── operator module ───────────────────────────────────────────────
    _OPERATOR_MAP = {
        f"operator.{name}": getattr(operator, name)
        for name in dir(operator)
        if not name.startswith("_")
    }
    if target_str in _OPERATOR_MAP:
        return _OPERATOR_MAP[target_str]

    # ── general importlib lookup ──────────────────────────────────────
    if "." in target_str:
        module_path, _, attr = target_str.rpartition(".")
        try:
            mod = importlib.import_module(module_path)
            return getattr(mod, attr)
        except (ImportError, AttributeError):
            pass

    logger.warning(f"[GraphConverter] Could not resolve target '{target_str}'; "
                   "it will be stored as a string placeholder.")
    return target_str


def _extract_metadata_from_node(node: Node) -> NodeMetadata:
    """Extract shape / dtype / device / ZeRO-3 / stage metadata from an FX node.

    Searches ``node.meta`` for the following keys in priority order:

    1. ``'val'`` — ``FakeTensor`` produced by dynamo / AOT-autograd.
    2. ``'tensor_meta'`` — ``TensorMetadata`` produced by
       ``torch.fx.passes.shape_prop.ShapeProp``.
    3. Custom keys: ``'ds_id'``, ``'ds_param_name'``, ``'stage_id'``.

    Args:
        node: Source ``torch.fx.Node``.

    Returns:
        Populated :class:`NodeMetadata`.
    """
    meta = NodeMetadata()

    # -- Shape / dtype / device from FakeTensor ('val') -----------------
    val = node.meta.get("val")
    if val is not None and isinstance(val, torch.Tensor):
        meta.shape = tuple(val.shape)
        meta.dtype = str(val.dtype)
        meta.device = str(val.device)
        meta.requires_grad = val.requires_grad

    # -- Fallback: TensorMetadata from ShapeProp ('-----------------------
    if meta.shape is None:
        tm = node.meta.get("tensor_meta")
        if tm is not None:
            meta.shape = tuple(tm.shape) if hasattr(tm, "shape") else None
            meta.dtype = str(tm.dtype) if hasattr(tm, "dtype") else None
            meta.device = str(tm.device) if hasattr(tm, "device") else None
            meta.requires_grad = bool(getattr(tm, "requires_grad", False))

    # -- ZeRO-3 metadata ------------------------------------------------
    meta.ds_id = node.meta.get("ds_id")
    meta.ds_param_name = node.meta.get("ds_param_name")

    # -- Pipeline metadata ----------------------------------------------
    meta.stage_id = node.meta.get("stage_id")

    # -- Operator-specific attributes (nn_module_stack, source_fn, etc.) -
    op_attrs: Dict[str, Any] = {}
    if "nn_module_stack" in node.meta:
        # Serialize module stack as a list of (type_name, fqn) pairs
        stack = node.meta["nn_module_stack"]
        op_attrs["nn_module_stack"] = [(str(v[0]), v[1]) if isinstance(v, tuple) else str(v)
                                       for v in (stack.values() if isinstance(stack, dict) else stack)]
    if "source_fn_stack" in node.meta:
        op_attrs["source_fn_stack"] = [str(s) for s in node.meta["source_fn_stack"]]
    meta.op_attrs = op_attrs

    return meta


# ---------------------------------------------------------------------------
# GraphConverter
# ---------------------------------------------------------------------------


class GraphConverter:
    """Convert between ``torch.fx.Graph``, ``torch.dynamo`` graphs, and
    the :class:`UnifiedGraph` intermediate representation.

    The converter is stateless; create one instance and call its methods
    freely from multiple threads (assuming the input graphs are not mutated
    concurrently).

    Example::

        converter = GraphConverter()

        # Merak symbolic-trace path
        gm = fx.symbolic_trace(model)
        unified = converter.fx_to_unified(gm.graph)

        # DeepCompile dynamo path
        unified2 = converter.dynamo_to_unified(dynamo_graph_module)

        # Round-trip back to fx.Graph
        fx_graph = converter.unified_to_fx(unified)
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fx_to_unified(self, fx_graph: fx.Graph, graph_metadata: Optional[Dict[str, Any]] = None) -> UnifiedGraph:
        """Convert a ``torch.fx.Graph`` to a :class:`UnifiedGraph`.

        This method is designed for graphs produced by Merak's
        :class:`~merak.core.fx.tracer.MerakTracer` (a subclass of
        ``HFTracer``) or by plain ``torch.fx.symbolic_trace``.

        Args:
            fx_graph: Source FX graph.  The graph must be well-formed
                (i.e. ``fx_graph.lint()`` should pass).
            graph_metadata: Optional extra annotations to attach at the
                graph level (e.g. ``{"trace_method": "symbolic"}``).

        Returns:
            Fully populated :class:`UnifiedGraph`.

        Raises:
            UnsupportedOperationError: If an unrecognised ``node.op`` is
                encountered.
            GraphConversionError: On any other conversion failure.
        """
        logger.debug("[GraphConverter] fx_to_unified: starting conversion")
        return self._graph_to_unified(fx_graph, source="fx", graph_metadata=graph_metadata)

    def dynamo_to_unified(self,
                          dynamo_graph: DynamoGraph,
                          graph_metadata: Optional[Dict[str, Any]] = None) -> UnifiedGraph:
        """Convert a dynamo-captured graph (``torch.fx.GraphModule``) to a
        :class:`UnifiedGraph`.

        Dynamo graphs differ from plain FX graphs mainly in the richness of
        ``node.meta``: they carry ``'val'`` (``FakeTensor``), making shape /
        dtype / device extraction reliable even for dynamic shapes.

        Args:
            dynamo_graph: A ``GraphModule`` produced by ``torch._dynamo``
                (typically passed to a custom backend as the ``gm``
                argument).
            graph_metadata: Optional extra annotations (e.g.
                ``{"trace_method": "dynamo", "aot_phase": "forward"}``).

        Returns:
            Fully populated :class:`UnifiedGraph`.

        Raises:
            GraphConversionError: On conversion failure.
        """
        if not isinstance(dynamo_graph, GraphModule):
            raise GraphConversionError(
                f"dynamo_to_unified expects a torch.fx.GraphModule, got {type(dynamo_graph).__name__}")

        meta = graph_metadata or {}
        meta.setdefault("trace_method", "dynamo")

        logger.debug("[GraphConverter] dynamo_to_unified: starting conversion")
        return self._graph_to_unified(dynamo_graph.graph, source="dynamo", graph_metadata=meta)

    def unified_to_fx(self, unified: UnifiedGraph, owning_module: Optional[GraphModule] = None) -> fx.Graph:
        """Reconstruct a ``torch.fx.Graph`` from a :class:`UnifiedGraph`.

        This is a *best-effort* reconstruction.  It faithfully preserves:

        * Graph topology (node order, inputs, outputs).
        * Node names, ops, and targets (via :func:`_resolve_target`).
        * Positional and keyword arguments.

        Metadata stored in :class:`NodeMetadata` is written back into
        ``node.meta`` so downstream passes (e.g. DeepCompile passes) can
        read ``stage_id``, ``ds_id``, etc.

        .. note::
            ``call_function`` targets that could not be resolved from their
            qualified-name string will be stored as raw strings.  Attempting
            to execute such a graph will raise ``TypeError``.

        Args:
            unified: Source :class:`UnifiedGraph`.
            owning_module: Optional ``GraphModule`` to associate with the
                reconstructed graph (needed if the graph contains
                ``call_module`` or ``get_attr`` nodes).

        Returns:
            Reconstructed ``torch.fx.Graph``.

        Raises:
            GraphConversionError: If a node argument references an unknown
                node.
        """
        logger.debug("[GraphConverter] unified_to_fx: starting reconstruction")
        graph = fx.Graph(owning_module=owning_module)
        node_map: Dict[str, fx.Node] = {}

        for name, unode in unified.nodes.items():
            args = tuple(_deserialize_arg(a, node_map) for a in unode.args)
            kwargs = {k: _deserialize_arg(v, node_map) for k, v in unode.kwargs.items()}
            target = _resolve_target(unode.op, unode.target)

            if unode.op == "placeholder":
                new_node = graph.placeholder(name=name)
            elif unode.op == "get_attr":
                new_node = graph.get_attr(qualified_name=target)
            elif unode.op == "call_function":
                new_node = graph.call_function(the_function=target, args=args, kwargs=kwargs)
            elif unode.op == "call_method":
                new_node = graph.call_method(method_name=target, args=args, kwargs=kwargs)
            elif unode.op == "call_module":
                new_node = graph.call_module(module_name=target, args=args, kwargs=kwargs)
            elif unode.op == "output":
                new_node = graph.output(result=args[0] if len(args) == 1 else args)
            else:
                raise UnsupportedOperationError(f"Cannot reconstruct node with op='{unode.op}'")

            new_node.name = name
            # Write metadata back into node.meta
            _write_metadata_to_node(new_node, unode.metadata)
            node_map[name] = new_node

        try:
            graph.lint()
        except Exception as exc:  # pragma: no cover
            logger.warning(f"[GraphConverter] Reconstructed graph failed lint: {exc}")

        logger.debug(f"[GraphConverter] unified_to_fx: reconstructed {len(node_map)} nodes")
        return graph

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _graph_to_unified(self,
                          graph: fx.Graph,
                          source: str,
                          graph_metadata: Optional[Dict[str, Any]] = None) -> UnifiedGraph:
        """Shared implementation for :meth:`fx_to_unified` and
        :meth:`dynamo_to_unified`.

        Args:
            graph: Source ``torch.fx.Graph``.
            source: Provenance tag (``"fx"`` or ``"dynamo"``).
            graph_metadata: Optional extra graph-level annotations.

        Returns:
            Populated :class:`UnifiedGraph`.
        """
        meta = graph_metadata or {}
        meta.setdefault("source", source)

        nodes: OrderedDict[str, UnifiedNode] = OrderedDict()
        input_names: List[str] = []
        output_names: List[str] = []

        _SUPPORTED_OPS = {"placeholder", "get_attr", "call_function", "call_method", "call_module", "output"}

        for node in graph.nodes:
            if node.op not in _SUPPORTED_OPS:
                raise UnsupportedOperationError(
                    f"Unsupported FX node op '{node.op}' on node '{node.name}'. "
                    f"Supported ops: {_SUPPORTED_OPS}")

            serialized_args = [_serialize_arg(a) for a in node.args]
            serialized_kwargs = {k: _serialize_arg(v) for k, v in node.kwargs.items()}
            node_meta = _extract_metadata_from_node(node)

            unode = UnifiedNode(
                name=node.name,
                op=node.op,
                target=_serialize_target(node.op, node.target),
                args=serialized_args,
                kwargs=serialized_kwargs,
                metadata=node_meta,
            )
            nodes[node.name] = unode

            if node.op == "placeholder":
                input_names.append(node.name)
            elif node.op == "output":
                output_names = _extract_output_names(node)

        unified = UnifiedGraph(
            nodes=nodes,
            input_names=input_names,
            output_names=output_names,
            metadata=meta,
        )
        logger.debug(f"[GraphConverter] Converted {len(nodes)} nodes from '{source}' graph "
                     f"(inputs={len(input_names)}, outputs={len(output_names)})")
        return unified


# ---------------------------------------------------------------------------
# Additional private helpers
# ---------------------------------------------------------------------------


def _extract_output_names(output_node: Node) -> List[str]:
    """Extract the list of output node names from an FX ``output`` node.

    Args:
        output_node: The ``output`` node of an FX graph.

    Returns:
        List of node names referenced by the output.
    """
    names: List[str] = []

    def _collect(val: Any) -> None:
        if isinstance(val, fx.Node):
            names.append(val.name)
        elif isinstance(val, (list, tuple)):
            for v in val:
                _collect(v)
        elif isinstance(val, dict):
            for v in val.values():
                _collect(v)

    for arg in output_node.args:
        _collect(arg)
    return names


def _write_metadata_to_node(node: fx.Node, metadata: NodeMetadata) -> None:
    """Write :class:`NodeMetadata` fields back into ``node.meta``.

    Args:
        node: Target ``torch.fx.Node``.
        metadata: Metadata to write.
    """
    if metadata.ds_id is not None:
        node.meta["ds_id"] = metadata.ds_id
    if metadata.ds_param_name is not None:
        node.meta["ds_param_name"] = metadata.ds_param_name
    if metadata.stage_id is not None:
        node.meta["stage_id"] = metadata.stage_id
    if metadata.shape is not None:
        # Re-create a lightweight tensor_meta-like dict for compatibility
        node.meta["shape"] = metadata.shape
    if metadata.dtype is not None:
        node.meta["dtype"] = metadata.dtype
    if metadata.device is not None:
        node.meta["device"] = metadata.device
