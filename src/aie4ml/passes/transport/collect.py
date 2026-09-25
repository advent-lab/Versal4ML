from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

from ...ir import OpNode
from ...op_impls.utils.tensor_view import map_view_axis
from .boundary import row_complete_writer_count
from .model import Connection, EdgeEntry, Endpoint


class TransportCollector:
    """Expand logical tensor/view connectivity into semantic transport entries."""

    def __init__(self, ctx):
        self.ctx = ctx

    def collect(self, nodes: List[OpNode]) -> List[EdgeEntry]:
        # Re-multicast relay: cut-in tensors sliced into row-groups get their graph-input PLIO
        # writer count PINNED to K/G here (K = PL kernel shard count, G = #row-groups) so the memtile
        # fans K writers out to the consumer's cascade columns instead of demanding one PLIO port per
        # column. Keyed by cut-in tensor name; consumed in _group_edges.
        self._graph_input_writer_counts: Dict[str, int] = {}
        return self._group_edges(self._collect_connections(nodes))

    def _collect_connections(self, nodes: List[OpNode]) -> List[Connection]:
        producers: Dict[str, Tuple[OpNode, str]] = {}

        # collect producers
        for n in nodes:
            inst = self._kernel_inst(n)
            if not inst:
                continue
            for t in getattr(n, 'outputs', []):
                tname = t.name
                pg = inst.ports.outputs[tname].group
                producers[tname] = (n, pg)

        connections: List[Connection] = []
        seen_outputs: set[str] = set()
        graph_output_names = set(self.ctx.ir.logical.output_tensor_names)
        for name in graph_output_names:
            tensor = self.ctx.ir.logical.tensors[name]
            if tensor.producer is not None and tensor.producer.op_type in ('slice', 'split'):
                raise NotImplementedError(f'{name}: slice-backed graph outputs are not implemented.')

        # inputs — skip parameter tensors
        for n in nodes:
            inst = self._kernel_inst(n)
            if not inst:
                continue
            for t in getattr(n, 'inputs', []):
                if t.is_parameter:
                    continue
                tname = t.name
                cg = inst.ports.inputs[tname].group
                concat_view = self._concat_view_for_tensor(t)
                if concat_view is not None:
                    connections.extend(self._concat_connections(n, t, cg, concat_view, producers))
                    seen_outputs.add(tname)
                    for item in concat_view.get('slices', []):
                        seen_outputs.add(str(item['input']))
                    continue
                slice_view = self._slice_view_for_tensor(t)
                if slice_view is not None:
                    connections.append(self._slice_connection(n, t, cg, slice_view, producers))
                    seen_outputs.add(tname)
                    seen_outputs.add(str(slice_view['source']))
                    continue
                if tname in producers:
                    p, pg = producers[tname]
                    connections.append(
                        Connection(
                            tname,
                            Endpoint(p, tname, pg),
                            Endpoint(n, tname, cg),
                        )
                    )
                    seen_outputs.add(tname)
                else:
                    connections.append(
                        Connection(
                            tname,
                            Endpoint(None, tname, 'graph_input'),
                            Endpoint(n, tname, cg),
                        )
                    )

        # graph outputs
        for n in nodes:
            inst = self._kernel_inst(n)
            if not inst:
                continue
            for t in getattr(n, 'outputs', []):
                tname = t.name
                if tname not in graph_output_names and tname in seen_outputs:
                    continue
                pg = inst.ports.outputs[tname].group
                connections.append(
                    Connection(
                        tname,
                        Endpoint(n, tname, pg),
                        None,
                    )
                )

        return connections

    def _concat_view_for_tensor(self, tensor) -> Optional[Dict[str, Any]]:
        producer = tensor.producer
        if producer is None or producer.op_type != 'concat':
            return None
        trait = producer.traits.get('concat_view')
        if trait is None:
            raise ValueError(f'{producer.name}: concat node is missing concat_view trait.')
        data = dict(trait.data)
        if data.get('output') != tensor.name:
            raise ValueError(f'{producer.name}: concat_view output does not match tensor {tensor.name!r}.')
        return data

    def _slice_view_for_tensor(self, tensor) -> Optional[Dict[str, Any]]:
        producer = tensor.producer
        if producer is None or producer.op_type not in ('slice', 'split'):
            return None
        trait = producer.traits.get('slice_view')
        if trait is None:
            raise ValueError(f'{producer.name}: {producer.op_type} node is missing slice_view trait.')
        data = dict(trait.data)
        matches = [item for item in data.get('slices', []) if item.get('output') == tensor.name]
        if len(matches) != 1:
            raise ValueError(f'{producer.name}: slice_view does not define output tensor {tensor.name!r} exactly once.')
        return {
            'source': str(data['source']),
            'axis': int(data['axis']),
            'start': int(matches[0]['start']),
            'extent': int(matches[0]['extent']),
        }

    def _slice_connection(
        self,
        consumer: OpNode,
        slice_tensor,
        consumer_group: str,
        slice_view: Dict[str, Any],
        producers: Dict[str, Tuple[OpNode, str]],
    ) -> Connection:
        source_name = str(slice_view['source'])
        producer, producer_group = self._kernel_source(
            slice_tensor.name,
            source_name,
            producers,
            view_kind='slice',
        )
        if producer is None:
            # Slice of a GRAPH INPUT (a PL-cut tensor, e.g. a LayerNorm output that
            # DecomposeMlpRows slices into MLP row-groups). There is no AIE producer to read
            # ports from; instead the graph-input buffer is the full source tensor and this
            # consumer reads a window of it. Compute the window (offset + full-buffer extent) in
            # the CONSUMER's buffer coordinates so graph_input_port_descs can deliver the slice.
            return self._graph_input_slice_connection(
                consumer, slice_tensor, consumer_group, source_name,
                int(slice_view['axis']), int(slice_view['start']), int(slice_view['extent']),
            )
        ports, offset_base, buffer_dimension = self._slice_producer_ports(
            producer,
            source_name,
            int(slice_view['axis']),
            int(slice_view['start']),
            int(slice_view['extent']),
        )
        return Connection(
            slice_tensor.name,
            Endpoint(
                producer,
                source_name,
                producer_group,
                ports=ports,
                offset_base=offset_base,
                buffer_dimension=buffer_dimension,
            ),
            Endpoint(consumer, slice_tensor.name, consumer_group),
        )

    def _graph_input_slice_connection(
        self, consumer: OpNode, slice_tensor, consumer_group: str, source_name: str,
        axis: int, start: int, extent: int,
    ) -> Connection:
        """A slice whose source is a graph input (a PL-cut tensor sliced into row-groups by
        DecomposeMlpRows). Each row-group buffer holds THIS slice's tokens (not a window of the full
        tensor). The PL kernel emits K row-partitioned output streams; a group covering extent tokens
        is written by K/G of them (row-contiguous), then the memtile fans those K/G writers out to
        the consumer's cascade columns. So logical_tensor is the cut-in (for PLIO/boundary
        accounting) and producer_port_count is pinned to K/G (see _pin_relay_writer_count).
        """
        self._pin_relay_writer_count(source_name, extent)
        return Connection(
            source_name,
            Endpoint(None, source_name, 'graph_input'),
            Endpoint(consumer, slice_tensor.name, consumer_group),
        )

    def _pin_relay_writer_count(self, cut_in_name: str, extent: int) -> None:
        """Pin the per-row-group PLIO writer count K/G for a sliced cut-in. K = PL kernel shard
        count = the cut-out producer's output port count; G = full_tokens / extent (the row-group
        count). Stored per cut-in tensor for _group_edges to apply."""
        cut = next((c for c in self.ctx.ir.logical.pl_cuts if c.cut_in_tensor == cut_in_name), None)
        if cut is None:
            return
        cut_out = cut.cut_out_tensors[0]
        producer = self.ctx.ir.logical.tensors[cut_out].producer
        if producer is None:
            return
        k = int(self._kernel_inst(producer).ports.outputs[cut_out].count)
        full = int(self.ctx.ir.logical.tensors[cut_in_name].shape[-2])  # token axis of (b, tok, feat)
        groups = max(1, full // int(extent))
        if k % groups != 0:
            raise NotImplementedError(
                f'{cut_in_name}: PL kernel shard count {k} is not divisible by {groups} row-groups; '
                'the re-multicast relay needs K/G whole streams per group.'
            )
        self._graph_input_writer_counts[cut_in_name] = k // groups

    def _slice_producer_ports(
        self, producer: OpNode, source_tensor: str, axis: int, start: int, extent: int
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
        inst = self._kernel_inst(producer)
        view = inst.config.io_views[source_tensor]
        axis_dim = self._view_axis_to_buffer_dim(view, axis)
        total_ports = int(inst.ports.outputs[source_tensor].count)
        end = int(start) + int(extent)

        overlapping = []
        for port in range(total_ports):
            desc = inst.variant.describe_output_staging(producer, inst.config, source_tensor, port, None)
            port_start, port_end = self._descriptor_axis_range(desc, axis_dim)
            if port_start < end and port_end > start:
                overlapping.append((int(port), port_start, port_end, desc))

        if not overlapping:
            raise NotImplementedError(
                f'{source_tensor}: slice range [{start}, {end}) overlaps no producer port on axis {axis}.'
            )

        # Whole-port slice: every overlapping port lies inside the slice, and together
        # they tile it exactly. This is the case when the producer partitions the SAME
        # axis being sliced (e.g. a row-partitioned LayerNorm sliced on the token axis).
        if all(port_start >= start and port_end <= end for _, port_start, port_end, _ in overlapping):
            ranges = sorted((port_start, port_end) for _, port_start, port_end, _ in overlapping)
            contiguous = all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
            if ranges[0][0] != start or ranges[-1][1] != end or not contiguous:
                raise NotImplementedError(
                    f'{source_tensor}: slice range [{start}, {end}) does not align exactly with producer ports.'
                )
            dims = list(overlapping[0][3]['buffer_dimension'])
            dims[axis_dim] = int(extent)
            base = tuple(int(start) if dim == axis_dim else 0 for dim in range(len(dims)))
            return tuple(port for port, _, _, _ in overlapping), base, tuple(dims)

        # Sub-port ("packed") slice: exactly ONE port overlaps and it strictly contains
        # the slice, so the sub-range can be read via offset_base + a narrowed
        # buffer_dimension. This covers the class-token slice (token 0 of a
        # row-partitioned producer, which lands wholly inside that producer's port 0).
        #
        # The single-port requirement is load-bearing. If the producer partitions a
        # DIFFERENT axis than the one being sliced (e.g. a feature-partitioned residual
        # Add sliced on the token axis), then EVERY port spans the full slice range on
        # the slice axis and each holds a different piece of the other axis. Returning
        # the first such port would silently drop the data in all the others -- a
        # miscompile, not an error. Refuse instead: the producer must be re-staged to
        # partition the slice axis (see the elementwise 'staging_contract' override).
        if len(overlapping) == 1:
            port, port_start, port_end, desc = overlapping[0]
            if port_start <= start and port_end >= end:
                dims = list(desc['buffer_dimension'])
                dims[axis_dim] = int(extent)
                base = tuple(int(start) if dim == axis_dim else 0 for dim in range(len(dims)))
                return (port,), base, tuple(dims)
            raise NotImplementedError(
                f'{source_tensor}: slice range [{start}, {end}) crosses producer port {port} '
                f'range [{port_start}, {port_end}); packed slice/relay is not implemented.'
            )

        spanning = [p for p, port_start, port_end, _ in overlapping if port_start <= start and port_end >= end]
        if len(spanning) > 1:
            raise NotImplementedError(
                f'{source_tensor}: slice range [{start}, {end}) on axis {axis} is spanned by '
                f'{len(spanning)} producer ports {spanning} of {producer.name!r}, i.e. the producer '
                f'partitions a different axis than the one being sliced. Each port holds only part of '
                f'the sliced data, so no single-port read is correct. Re-stage the producer to partition '
                f'axis {axis} (for an elementwise op, pin staging_contract).'
            )
        raise NotImplementedError(
            f'{source_tensor}: slice range [{start}, {end}) does not align exactly with producer ports.'
        )

    def _concat_connections(
        self,
        consumer: OpNode,
        concat_tensor,
        consumer_group: str,
        concat_view: Dict[str, Any],
        producers: Dict[str, Tuple[OpNode, str]],
    ) -> List[Connection]:
        ports_by_source = self._concat_consumer_ports(consumer, concat_tensor.name, concat_view)
        conns: List[Connection] = []
        for item in concat_view.get('slices', []):
            source_name = str(item['input'])
            ports = tuple(ports_by_source.get(source_name, ()))
            if not ports:
                continue
            offset_base = self._concat_consumer_offset_base(
                consumer, concat_tensor.name, concat_view, int(item['start'])
            )
            producer, producer_group = self._kernel_source(
                concat_tensor.name,
                source_name,
                producers,
                view_kind='concat',
            )
            conns.append(
                Connection(
                    concat_tensor.name,
                    Endpoint(producer, source_name, producer_group),
                    Endpoint(
                        consumer,
                        concat_tensor.name,
                        consumer_group,
                        ports=ports,
                        offset_base=offset_base,
                    ),
                )
            )
        return conns

    def _concat_consumer_offset_base(
        self, consumer: OpNode, concat_tensor: str, concat_view: Dict[str, Any], start: int
    ) -> Tuple[int, ...]:
        inst = self._kernel_inst(consumer)
        view = inst.config.io_views[concat_tensor]
        axis_dim = self._view_axis_to_buffer_dim(view, int(concat_view['axis']))
        return tuple(int(start) if dim == axis_dim else 0 for dim in range(view.rank))

    def _concat_consumer_ports(
        self, consumer: OpNode, concat_tensor: str, concat_view: Dict[str, Any]
    ) -> Dict[str, List[int]]:
        inst = self._kernel_inst(consumer)
        if inst is None:
            raise RuntimeError(f'{concat_tensor}: concat consumer {consumer.name!r} is not resolved.')
        total_ports = int(inst.ports.inputs[concat_tensor].count)
        slices = [
            (str(item['input']), int(item['start']), int(item['start']) + int(item['extent']))
            for item in concat_view.get('slices', [])
        ]
        if not slices:
            raise ValueError(f'{concat_tensor}: concat_view has no input slices.')

        out: Dict[str, List[int]] = {name: [] for name, _, _ in slices}
        axis = int(concat_view['axis'])
        view = inst.config.io_views[concat_tensor]
        axis_dim = self._view_axis_to_buffer_dim(view, axis)
        for port in range(total_ports):
            desc = inst.variant.describe_input_staging(consumer, inst.config, concat_tensor, port, None, None)
            start, end = self._descriptor_axis_range(desc, axis_dim)

            owners = [name for name, lo, hi in slices if start >= lo and end <= hi]
            if len(owners) != 1:
                raise NotImplementedError(
                    f'{concat_tensor}: concat consumer port {port} axis {axis} range [{start}, {end}) does not '
                    'fit exactly inside one concat input slice; packed concat/relay is not implemented.'
                )
            out[owners[0]].append(int(port))
        return out

    @staticmethod
    def _descriptor_axis_range(desc: Dict[str, Any], dim: int) -> Tuple[int, int]:
        start = int(desc['offset'][dim])
        extent = int(desc['io_tiling_dimension'][dim])
        if extent <= 0:
            raise RuntimeError(f'invalid descriptor extent {extent} on dim{dim}.')
        return start, start + extent

    @staticmethod
    def _view_axis_to_buffer_dim(view, axis: int) -> int:
        rank = int(view.rank)
        normalized = int(axis)
        if normalized < 0:
            normalized += rank
        if normalized < 0 or normalized >= rank:
            raise ValueError(f'view axis {axis} is out of range for rank {rank}.')
        real_axis = map_view_axis(view, normalized)
        return int(view.buffer_order.index(int(real_axis)))

    # -------------------------------------------------------------------------
    # Group edges
    # -------------------------------------------------------------------------

    def _group_edges(self, connections: Iterable[Connection]) -> List[EdgeEntry]:
        grouped: Dict[Tuple[str, str, str, str], EdgeEntry] = {}

        for c in connections:
            consumer = c.consumer
            consumer_tensor = consumer.tensor if consumer is not None else c.logical_tensor
            consumer_group = consumer.group if consumer is not None else 'graph_output'
            key = (c.producer.tensor, c.producer.group, consumer_tensor, consumer_group)
            if key not in grouped:
                grouped[key] = EdgeEntry(
                    logical_tensor=c.logical_tensor,
                    producer=c.producer,
                    producer_port_count=self._producer_port_count(c.producer),
                )

            e = grouped[key]
            if e.producer != c.producer:
                raise RuntimeError(f'{c.logical_tensor}: inconsistent producer endpoint for grouped edge.')

            if c.consumer is None:
                e.graph_output = True
            else:
                e.consumers.append(c)
                if c.producer.node is None:
                    pinned = self._graph_input_writer_counts.get(c.logical_tensor)
                    if pinned is not None:
                        # Re-multicast relay: K/G PLIO writers feed the memtile, which fans out to
                        # the consumer's cascade columns -- do NOT bump to the consumer port count.
                        e.producer_port_count = int(pinned)
                    else:
                        e.producer_port_count = row_complete_writer_count(
                            self.ctx,
                            c.logical_tensor,
                            max(e.producer_port_count, self._consumer_port_count(c.consumer)),
                        )

        return list(grouped.values())

    def _kernel_source(
        self,
        logical_tensor: str,
        source_name: str,
        producers: Dict[str, Tuple[OpNode, str]],
        *,
        view_kind: str,
    ) -> Tuple[OpNode, str]:
        if source_name in producers:
            return producers[source_name]

        tensor = self.ctx.ir.logical.tensors.get(source_name)
        if tensor is None:
            raise ValueError(f'{logical_tensor}: {view_kind} source tensor {source_name!r} does not exist.')
        if tensor.producer is not None and tensor.producer.is_placeholder:
            raise NotImplementedError(
                f'{logical_tensor}: chained view transport through {tensor.producer.op_type} '
                f'{tensor.producer.name!r} is not implemented.'
            )
        if tensor.producer is not None:
            raise RuntimeError(
                f'{logical_tensor}: {view_kind} source producer {tensor.producer.name!r} has no resolved '
                'execution output.'
            )
        if source_name not in self.ctx.ir.logical.input_tensor_names:
            raise RuntimeError(
                f'{logical_tensor}: {view_kind} source tensor {source_name!r} has no producer and is not a '
                'declared graph input.'
            )
        # A view (slice) whose source is a graph input -- e.g. a PL-cut LayerNorm output (cut_in
        # tensor) that DecomposeMlpRows then slices into MLP row-groups. There is no AIE producer;
        # the graph input itself is the source. Signal that with a (None, 'graph_input') endpoint so
        # the caller routes the slice as a windowed read of the graph-input buffer.
        return (None, 'graph_input')

    def _kernel_inst(self, node):
        return self.ctx.ir.execution.get(node.name) if node else None

    def _producer_port_count(self, endpoint: Endpoint):
        if endpoint.node is None:
            return 1
        total = self._kernel_inst(endpoint.node).ports.outputs[endpoint.tensor].count
        return len(endpoint.selected_ports(total))

    def _consumer_port_count(self, endpoint: Endpoint):
        total = self._kernel_inst(endpoint.node).ports.inputs[endpoint.tensor].count
        return len(endpoint.selected_ports(total))
