# Copyright 2025 D. Danopoulos, aie4ml
# SPDX-License-Identifier: Apache-2.0

"""Lower hls4ml model graphs to the AIE IR."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
from hls4ml.model.optimizer.optimizer import ModelOptimizerPass

from ...device_catalog import load_device_catalog
from ...ir import (
    BackendPolicies,
    LogicalIR,
    OpNode,
    TensorVar,
    ensure_backend_context,
    set_input_roles,
)
from ...ir.context import AIEBackendContext, DeviceSpec, ProjectConfig
from ...passes.utils import is_pointwise_dense
from ..common import register_default_traits
from .utils import _create_weight_tensors, _get_post_activation_precision, _precision_of, extract_layer_directives


class LowerToAieIr(ModelOptimizerPass):
    """Build the shared IR graph from the frontend model."""

    def __init__(self):
        self.name = 'lower_to_aie_ir'

    def transform(self, model) -> bool:
        ctx = ensure_backend_context(model, lambda: self._create_context(model))
        ctx.reset_ir()

        graph: LogicalIR = ctx.ir.logical
        layers = list(model.get_layers())
        input_var = model.get_input_variables()[0]
        batch_size = int(model.config.get_config_value('AIEConfig', {})['BatchSize'])
        batch_included = bool(ctx.policies.tensors_have_batch)

        def _canon(shape):
            dims = [int(x) for x in shape]
            return tuple(dims) if batch_included else tuple([batch_size] + dims)

        if input_var.name not in graph.tensors:
            graph.add_tensor(
                TensorVar(
                    name=input_var.name,
                    shape=_canon(input_var.shape),
                    precision=_precision_of(input_var),
                )
            )
        graph.mark_graph_input(input_var.name)

        for layer in layers:
            var = model.output_vars[layer.name]
            if var.name not in graph.tensors:
                prec = _precision_of(var)
                if layer.class_name == 'Dense' or is_pointwise_dense(layer):
                    # hls4ml may remove the following linear activation before lowering,
                    # leaving the Dense output var at accumulator precision.  Recover the
                    # correct post-activation precision from the config if possible.
                    override = _get_post_activation_precision(layer, model)
                    if override is not None:
                        prec = override
                graph.add_tensor(
                    TensorVar(
                        name=var.name,
                        shape=_canon(var.shape),
                        precision=prec,
                    )
                )

        node_map: Dict[str, OpNode] = {}
        param_tensors: Dict[str, tuple] = {}
        created_nodes = set()

        for layer in layers:
            node = OpNode(
                name=f'{layer.name}_aie',
                op_type=self._map_op_type(layer),
                dialect=ctx.device.dialect,
            )
            if layer.class_name.lower() == 'input':
                node.is_placeholder = True
            self._collect_metadata(layer, node)
            node.directives.update(extract_layer_directives(layer, model))

            if node.op_type == 'dense':
                weight_tv, bias_tv = _create_weight_tensors(layer, graph)
                param_tensors[layer.name] = (weight_tv, bias_tv)

            if node.op_type == 'layer_norm':
                for weight_name, role in (('scale', 'gamma'), ('bias', 'beta')):
                    wvar = layer.weights.get(weight_name)
                    if wvar is None:
                        raise RuntimeError(f'{layer.name}: LayerNormalization missing {weight_name!r} weight.')
                    intent = _precision_of(wvar)
                    tv = TensorVar(
                        name=f'{layer.name}_{role}',
                        shape=np.asarray(wvar.data).shape,
                        precision=intent,
                        data=wvar.data,
                    )
                    graph.add_tensor(tv)
                    if weight_name == 'scale':
                        gamma_tv = tv
                    else:
                        beta_tv = tv
                param_tensors[layer.name] = (gamma_tv, beta_tv)

            var = model.output_vars[layer.name]
            tv = graph.tensors[var.name]
            tv.producer = node
            node.outputs.append(tv)
            if node.op_type == 'transpose':
                self._normalize_transpose_perm(node, tv.shape)
            graph.add_node(node)
            node_map[layer.name] = node
            created_nodes.add(layer.name)

        for layer in layers:
            if layer.name not in created_nodes:
                continue
            node = node_map[layer.name]
            if layer.class_name.lower() == 'input':
                continue

            for src in layer.inputs:
                var = input_var if src == 'input' else model.output_vars[src]
                tv = graph.tensors[var.name]
                node.inputs.append(tv)
                tv.consumers.append(node)

            if layer.name in param_tensors:
                weight_tv, bias_tv = param_tensors[layer.name]
                node.inputs.append(weight_tv)
                if bias_tv is not None:
                    node.inputs.append(bias_tv)

            role_names = list(node.metadata.get('input_roles') or [])
            if role_names:
                set_input_roles(node, node.inputs, role_names)

        for out_var in model.get_output_variables():
            graph.mark_graph_output(out_var.name)

        if ctx.aie_config.get('TraceIR', False):
            from ...passes.trace import dump_logical_ir
            dump_logical_ir(ctx, tag='lower_to_aie_ir')

        return True

    def _collect_metadata(self, layer, node) -> None:
        meta: Dict[str, Any] = {}

        if layer.class_name == 'Dense' or is_pointwise_dense(layer):
            if layer.class_name == 'Dense':
                n_in = layer.get_attr('n_in')
                n_out = layer.get_attr('n_out')
            else:
                n_in = layer.get_attr('n_chan')
                n_out = layer.get_attr('n_filt')
            if n_in is None or n_out is None:
                raise ValueError(f'{layer.name}: missing n_in/n_out for {layer.class_name}.')
            meta['n_in'] = int(n_in)
            meta['n_out'] = int(n_out)
            meta['use_bias'] = layer.get_attr('bias_data') is not None
            meta['input_roles'] = ['lhs', 'rhs'] + (['bias'] if meta['use_bias'] else [])

        if layer.class_name == 'ApplyAlpha':
            scale = layer.get_attr('scale_data')
            if scale is not None:
                meta['scale'] = np.asarray(scale, dtype=np.float64).flatten().tolist()

        if layer.class_name == 'LayerNormalization':
            meta['input_roles'] = ['lhs', 'gamma', 'beta']
            epsilon = layer.get_attr('epsilon')
            if epsilon is not None:
                meta['epsilon'] = float(epsilon)

        if layer.class_name == 'Activation':
            meta['input_roles'] = ['lhs']
            act = (layer.get_attr('activation', '') or '').lower()
            if act:
                meta['activation'] = act

        if layer.class_name == 'Softmax':
            meta['input_roles'] = ['lhs']
            axis = layer.get_attr('axis')
            meta['softmax_axis'] = int(axis) if axis is not None else -1

        if layer.class_name == 'Concatenate':
            n_inputs = len(layer.inputs) if getattr(layer, 'inputs', None) else 2
            meta['input_roles'] = [f'in{i}' for i in range(n_inputs)]
            axis = layer.get_attr('axis')
            axis = int(axis) if axis is not None else -1
            meta['axis'] = axis            # FoldViewOps._fold_concat reads 'axis'
            meta['concat_axis'] = axis
            meta['n_inputs'] = n_inputs

        if layer.class_name == 'Transpose':
            meta['input_roles'] = ['lhs']
            perm = layer.get_attr('perm')
            if perm is None:
                raise ValueError(f'{layer.name}: missing Transpose perm attribute.')
            meta['perm'] = [int(x) for x in perm]
            meta['data_format'] = layer.get_attr('data_format')

        if layer.class_name == 'BatchedMatMul':
            # Runtime a@b of two activation tensors (Q·Kᵀ, attn·V). The AIE
            # backend decomposes this into per-head rank-2 matmuls before resolve.
            meta['input_roles'] = ['lhs', 'rhs']
            meta['use_bias'] = False
            meta['transpose_b'] = bool(layer.get_attr('transpose_b', False))
            scale = layer.get_attr('scale', 1.0)
            meta['scale'] = float(scale) if scale is not None else 1.0

        if layer.class_name == 'Reshape':
            # Pure view; consumed/removed by the attention-decomposition pass.
            meta['input_roles'] = ['lhs']
            target = layer.get_attr('target_shape')
            if target is not None:
                meta['target_shape'] = [int(x) for x in target]

        if layer.class_name == 'ClassTokenSlice':
            # Take token 0 along the sequence axis: (batch, N, D) -> (batch, 1, D).
            # axis=-2 is the sequence axis; _fold_slice normalizes it against rank.
            meta['input_roles'] = ['lhs']
            meta['axis'] = -2
            meta['slices'] = [{'start': 0, 'extent': 1}]
            meta['layer_class'] = 'Slice'
            meta['source_class'] = 'ClassTokenSlice'

        if layer.class_name == 'Merge' and (layer.get_attr('op', '') or '').lower() == 'add':
            # Residual add (keras Add) -> elementwise add op.
            meta['input_roles'] = ['lhs', 'rhs']

        if layer.class_name == 'Dot':
            # Dot with axes contracts two activation tensors — map to MatMul.
            # Rank-1: (batch, K) x (batch, K) → (batch, 1)
            # Rank-2: (batch, M, K) x (batch, K, N) → (batch, M, N)
            inp1 = layer.get_input_variable(layer.inputs[0])
            inp2 = layer.get_input_variable(layer.inputs[1])
            meta['input_roles'] = ['lhs', 'rhs']
            meta['use_bias'] = False

            axes_cfg = layer.get_attr('axes', 1)
            if isinstance(axes_cfg, int):
                ax_a = ax_b = int(axes_cfg) - 1  # convert keras axis (with batch) to shape index
            else:
                ax_a = int(axes_cfg[0]) - 1
                ax_b = int(axes_cfg[1]) - 1
            K = int(inp1.shape[ax_a])
            dims_a = [inp1.shape[i] for i in range(len(inp1.shape)) if i != ax_a]
            dims_b = [inp2.shape[i] for i in range(len(inp2.shape)) if i != ax_b]
            meta['n_in'] = K
            meta['n_out'] = int(np.prod(dims_a + dims_b)) if (dims_a or dims_b) else 1

        meta['layer_class'] = 'MatMul' if layer.class_name == 'Dot' else layer.class_name
        if is_pointwise_dense(layer):
            meta['source_class'] = layer.class_name
            meta['layer_class'] = 'Dense'
        if layer.class_name == 'Concatenate':
            # Route to the zero-copy concat_view path (FoldViewOps), not the legacy
            # MaterializeConcatBuffers path which keys off layer_class == 'Concatenate'
            # and expects concat_resolved metadata this virtual concat never carries.
            meta['layer_class'] = 'Concat'
        meta['source_layer'] = layer.name

        if meta:
            node.metadata.update(meta)

    def _create_context(self, model) -> AIEBackendContext:
        config = model.config
        aie_cfg = config.get_config_value('AIEConfig', {}) or {}
        part_name = aie_cfg.get('Part') or config.get_config_value('Part') or aie_cfg.get('Device') or 'unknown_part'

        catalog = load_device_catalog()
        device_entry = catalog.get(part_name, {}) or catalog.get(part_name.lower(), {})
        merged = dict(device_entry)
        merged.update(aie_cfg)
        if 'Generation' not in merged:
            merged['Generation'] = device_entry.get('Generation', '')

        device = DeviceSpec.from_config(part_name, merged)
        policies = BackendPolicies(
            fusion=config.get_config_value('AIEFusionPolicy', {}) or {},
            decomposition=config.get_config_value('AIEDecompositionPolicy', {}) or {},
            pack=config.get_config_value('AIEPackPolicy', {}) or {},
            cache=config.get_config_value('AIECachePolicy', {}) or {},
            tensors_have_batch=bool(
                (config.get_config_value('AIEFrontendPolicy', {}) or {}).get('TensorsHaveBatch', False)
            ),
        )

        project_config = ProjectConfig(
            output_dir=Path(config.get_output_dir()),
            project_name=config.get_project_name(),
            stamp=config.get_config_value('Stamp'),
            custom_sources=dict(config.backend.get_custom_source()),
        )
        ctx = AIEBackendContext(device=device, policies=policies, project_config=project_config, aie_config=aie_cfg)
        register_default_traits(ctx)
        return ctx

    def _map_op_type(self, layer) -> str:
        if layer.class_name in ('Dense',) or is_pointwise_dense(layer):
            return 'dense'
        if layer.class_name == 'Dot':
            return 'matmul'
        if layer.class_name == 'BatchedMatMul':
            # Decomposed into rank-2 matmul instances before resolve.
            return 'batched_matmul'
        if layer.class_name == 'Transpose':
            return 'transpose'
        if layer.class_name == 'LayerNormalization':
            return 'layer_norm'
        if layer.class_name == 'ClassTokenSlice':
            return 'slice'
        if layer.class_name == 'Concatenate':
            # Same virtual-concat op the attention head decomposition emits: folded
            # into a concat_view by FoldViewOps and realized as staggered shared-buffer
            # writers, so a feature-axis Concatenate in the model (e.g. the split MLP
            # fc1) is handled without a dedicated kernel.
            return 'concat'
        if layer.class_name == 'Merge' and (layer.get_attr('op', '') or '').lower() == 'add':
            return 'add'
        return layer.class_name.lower()

    def _normalize_transpose_perm(self, node: OpNode, output_shape) -> None:
        perm = node.metadata.get('perm')
        rank = len([int(x) for x in output_shape])
        if len(perm) == rank - 1:
            node.metadata['perm'] = [0] + [int(p) + 1 for p in perm]
