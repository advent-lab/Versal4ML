# Copyright 2025 aie4ml
# SPDX-License-Identifier: Apache-2.0

"""Materialize virtual Concatenate nodes as MemTile shared-buffer joins.

Concatenate nodes have no AIE kernel instance. Instead this pass records a
side-table describing how each Concat output tensor should be realized as a
single shared_buffer in the MemTile with multiple writers at staggered
offsets along the concat axis. The memory planner consumes this table to
synthesize the corresponding buffer.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..ir import get_backend_context
from .base import AIEPass


class MaterializeConcatBuffers(AIEPass):
    def __init__(self):
        self.name = 'materialize_concat_buffers'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)

        plans: Dict[str, Dict[str, Any]] = {}
        for node in ctx.ir.logical:
            if node.metadata.get('layer_class') != 'Concatenate':
                continue
            resolved = node.metadata.get('concat_resolved')
            if resolved is None:
                raise RuntimeError(
                    f'{node.name}: Concatenate node missing concat_resolved metadata; '
                    'Resolve pass must run before MaterializeConcatBuffers.'
                )

            inputs = [t for t in node.inputs if not t.is_parameter]
            if len(node.outputs) != 1:
                raise RuntimeError(f'{node.name}: concatenate must have exactly one output.')
            output_tensor = node.outputs[0]

            writers: List[Dict[str, Any]] = []
            for input_tensor, offset, dim_size in zip(
                inputs, resolved['concat_offsets'], resolved['concat_dims']
            ):
                if input_tensor.producer is None:
                    raise RuntimeError(
                        f'{node.name}: concat input {input_tensor.name} has no producer; '
                        'graph-input concat is not supported in v1.'
                    )
                writers.append(
                    {
                        'producer_node_name': input_tensor.producer.name,
                        'source_tensor_name': input_tensor.name,
                        'offset': int(offset),
                        'dim_size': int(dim_size),
                    }
                )

            plans[output_tensor.name] = {
                'concat_node_name': node.name,
                'axis': int(resolved['concat_axis']),
                'output_shape': [int(x) for x in output_tensor.shape],
                'writers': writers,
                'source_tensor_names': [w['source_tensor_name'] for w in writers],
            }

        ctx.ir.physical.plan['concat_joins'] = plans
        return bool(plans)
