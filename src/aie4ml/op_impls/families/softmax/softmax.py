from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from ....ir.graph import input_tensor_for_role
from ...base import (
    OpImplConfig,
    OpImplFootprint,
    OpImplPlacementContext,
    OpImplSelectionContext,
    OpImplVariant,
)


@dataclass(frozen=True)
class SoftmaxOpImplParameters:
    """Softmax-specific compile-time parameters for the selected AIE implementation."""

    precision: Dict[str, Any]
    softmax_axis: int
    softmax_dim: int
    n_elements: int
    batch_size: int
    io_shapes: Dict[str, Any]


class SoftmaxOpImplVariant(OpImplVariant):
    """Single-tile int8 softmax (Dummy implementation)."""

    def supports(self, context: OpImplSelectionContext) -> bool:
        return super().supports(context)

    def build_config(self, context: OpImplSelectionContext) -> OpImplConfig:
        attrs = context.attributes
        scalars = dict(attrs.scalars)

        precision = {
            key: attrs.numeric.get(key)
            for key in ('lhs', 'output')
            if attrs.numeric.get(key) is not None
        }

        params = SoftmaxOpImplParameters(
            precision=precision,
            softmax_axis=int(scalars['softmax_axis']),
            softmax_dim=int(scalars['softmax_dim']),
            n_elements=int(scalars['n_elements']),
            batch_size=int(scalars['batch_size']),
            io_shapes=scalars['io_shapes'],
        )

        return OpImplConfig(
            variant_id=self.variant_id,
            param_template='softmax',
            graph_header='softmax_graph.h',
            graph_name='softmax_graph',
            parameters=params,
            ports=self._build_port_map(context, 1, 1),
            io_route=dict(attrs.io_route),
        )

    def tiling_options(self, generation: str, query: Any) -> List:
        return []

    def pack(self, inst) -> Dict[str, Any]:
        # Softmax has no learnable parameters — LUT is embedded in the kernel.
        return {}

    def get_artifacts(self, inst) -> List:
        return []

    def footprint(self, context: OpImplPlacementContext) -> OpImplFootprint:
        return OpImplFootprint(width=1, height=1)

    def describe_output_staging(self, node, config, tensor_name, port, buf_dims=None):
        return self._softmax_staging(node, config, tensor_name, 'outputs', 'write', buf_dims)

    def describe_input_staging(self, consumer, config, tensor_name, port, buf_dims=None, producer=None):
        return self._softmax_staging(consumer, config, tensor_name, 'inputs', 'read', buf_dims)

    def _softmax_staging(self, node, config, tensor_name, direction, access, buf_dims):
        p = config.parameters
        shapes = p.io_shapes[direction][tensor_name]
        logical = [int(x) for x in shapes['logical']]
        rank = len(logical)

        io_trait = node.traits.get('io_view')
        view = (io_trait.data.get(direction, {}).get(tensor_name, {}) if io_trait else {})
        buffer_order = view.get('buffer_order', list(reversed(range(rank))))

        buffer_dimension = (
            [int(shapes['padded'][i]) for i in buffer_order]
            if buf_dims is None
            else [int(x) for x in buf_dims]
        )
        real_dimension = [int(shapes['real'][i]) for i in buffer_order]

        # feature axis = last logical dim; independent axis = second-to-last
        feat_dim = buffer_order.index(rank - 1)
        indep_dim = buffer_order.index(rank - 2) if rank >= 2 else 0

        # Single-tile: one pass over the full buffer, no sub-tiling
        tile_traversal = [
            {'dimension': d, 'stride': buffer_dimension[d], 'wrap': 1}
            for d in range(rank)
        ]

        return {
            'access': access,
            'buffer_dimension': buffer_dimension,
            'tiling_dimension': list(buffer_dimension),
            'offset': [0] * rank,
            'tile_traversal': tile_traversal,
            'io_tiling_dimension': real_dimension,
            'io_boundary_dimension': real_dimension,
            'slice_dimension': feat_dim,
            'feature_dimension': feat_dim,
            'independent_dimension': indep_dim,
        }
