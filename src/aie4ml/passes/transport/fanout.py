from __future__ import annotations

import copy

from ...ir import get_backend_context
from ..base import AIEPass
from .boundary import row_complete_writer_count


class LegalizeFanoutEntries(AIEPass):
    def __init__(self):
        self.name = 'legalize_fanout_entries'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)
        state = ctx.ir.physical.plan['_memory_plan_state']
        entries = state['entries']

        changed = False
        rewritten = []

        for entry in entries:
            needs_consumer_split = len(entry.consumers) > 1
            needs_output_split = entry.graph_output and bool(entry.consumers)

            if not needs_consumer_split and not needs_output_split:
                rewritten.append(entry)
                continue

            changed = True

            if needs_output_split:
                output_only = copy.copy(entry)
                output_only.consumers = []
                output_only.graph_output = True
                rewritten.append(output_only)

            for conn in entry.consumers:
                replica = copy.copy(entry)
                replica.consumers = [conn]
                replica.graph_output = False
                # A graph input has no on-chip producer, so the external feed can
                # adopt each consumer's own port count. Without this, a fanned-out
                # graph input inherits max(consumer ports) and mismatches consumers
                # that take fewer ports (e.g. LayerNorm=8 vs a residual add=1).
                if replica.producer.node is None and conn.consumer is not None:
                    inst = ctx.ir.execution.get(conn.consumer.node.name)
                    total = inst.ports.inputs[conn.consumer.tensor].count
                    replica.producer_port_count = row_complete_writer_count(
                        ctx, entry.logical_tensor, len(conn.consumer.selected_ports(total))
                    )
                rewritten.append(replica)

        state['entries'] = rewritten

        for entry in state['entries']:
            if len(entry.consumers) > 1:
                raise RuntimeError(
                    f'{entry.logical_tensor}: unsupported split transport; '
                    f'fanout legalization left {len(entry.consumers)} consumers on one entry.'
                )
            if entry.consumers and entry.graph_output:
                raise RuntimeError(
                    f'{entry.logical_tensor}: unsupported boundary transport mix; '
                    'fanout legalization must separate graph-output legs from consumer legs.'
                )

        return changed
