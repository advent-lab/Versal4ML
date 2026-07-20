"""IR trace utility — dumps the full IR state after each pass."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import IO, Optional


# Module-level counter for ordering dump files.
_pass_counter: int = 0


def format_precision(prec) -> str:
    """Format a precision intent as a short human-readable string."""
    if prec is None:
        return 'None'
    from ..aie_types import FloatIntent, QuantIntent
    if isinstance(prec, QuantIntent):
        return f'fixed<{prec.width},{prec.frac}>'
    if isinstance(prec, FloatIntent):
        return f'{prec.format.value}({prec.width}b)'
    return repr(prec)


def dump_logical_ir(ctx, tag: str = '', file: Optional[IO] = None) -> None:
    """Write a human-readable snapshot of the full IR (logical + execution + physical).

    When tracing is enabled the dump is written to a numbered file under
    ``<output_dir>_ir/``.  The console gets a one-line pointer.

    Parameters
    ----------
    ctx : AIEBackendContext
        The backend context whose IR to dump.
    tag : str
        Label for this snapshot (e.g. the pass name).
    file : IO, optional
        Console output stream.  Defaults to sys.stdout.
    """
    global _pass_counter
    _pass_counter += 1

    console = file or sys.stdout
    trace_dir = _trace_dir(ctx)

    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        filename = f'{_pass_counter:02d}_{_sanitize(tag)}.txt'
        filepath = trace_dir / filename
        with open(filepath, 'w') as f:
            _write_snapshot(f, ctx, tag)
        console.write(f'[TraceIR] wrote {filepath}\n')
        console.flush()
    else:
        _write_snapshot(console, ctx, tag)


def _trace_dir(ctx) -> Optional[Path]:
    """Return the IR trace directory, or None if file tracing is not configured."""
    try:
        output_dir = ctx.project_config.output_dir
    except AttributeError:
        return None
    if output_dir is None:
        return None
    return Path(str(output_dir) + '_ir')


def _sanitize(name: str) -> str:
    """Sanitize a pass name for use as a filename component."""
    return name.replace(' ', '_').replace('/', '_').replace('\\', '_')


# ---------------------------------------------------------------------------
# Full snapshot writer
# ---------------------------------------------------------------------------

def _write_snapshot(out: IO, ctx, tag: str) -> None:
    """Write a full IR snapshot (logical + execution + physical) to the given stream."""
    sep = '=' * 64

    out.write(f'{sep}\n')
    out.write(f' IR after: {tag}\n')
    out.write(f'{sep}\n')

    _write_logical_section(out, ctx)
    _write_execution_section(out, ctx)
    _write_physical_section(out, ctx)

    out.write(f'{sep}\n')
    out.flush()


# ---------------------------------------------------------------------------
# Logical IR
# ---------------------------------------------------------------------------

def _write_logical_section(out: IO, ctx) -> None:
    graph = ctx.ir.logical

    out.write('\n--- Logical IR ---\n')

    # Tensors
    out.write('\nTensors:\n')
    for name in graph.input_tensor_names:
        tv = graph.tensors.get(name)
        if tv:
            _write_tensor(out, tv, label='[INPUT]')

    for name, tv in graph.tensors.items():
        if name in graph.input_tensor_names:
            continue
        label = '[OUTPUT]' if name in graph.output_tensor_names else ''
        _write_tensor(out, tv, label=label)

    # Nodes
    out.write('\nNodes:\n')
    for node in graph.nodes:
        out.write(f'\n  {node.name}  [{node.op_type}]\n')

        for i, t in enumerate(node.inputs):
            role = ''
            roles = node.metadata.get('input_roles', [])
            if i < len(roles):
                role = f' ({roles[i]})'
            param = ' [param]' if t.is_parameter else ''
            out.write(f'    in:  {t.name}  {format_precision(t.precision)}{role}{param}\n')

        for t in node.outputs:
            out.write(f'    out: {t.name}  {tuple(int(x) for x in t.shape)}  {format_precision(t.precision)}\n')

        if node.traits:
            for tname, trait in node.traits.items():
                out.write(f'    trait: {tname} = {trait.data}\n')

        _write_metadata(out, node)


# ---------------------------------------------------------------------------
# Execution IR
# ---------------------------------------------------------------------------

def _write_execution_section(out: IO, ctx) -> None:
    execution = ctx.ir.execution
    instances = list(execution)
    if not instances:
        return

    out.write('\n--- Execution IR ---\n\n')

    for inst in instances:
        variant_id = getattr(inst.variant, 'variant_id', '?')
        out.write(f'  {inst.name}  variant={variant_id}\n')
        out.write(f'    template={inst.param_template}  graph={inst.graph_name}\n')

        # Ports
        if inst.ports:
            for tensor_name, binding in inst.ports.inputs.items():
                out.write(f'    port.in:  {tensor_name}  group={binding.group}  count={binding.count}\n')
            for tensor_name, binding in inst.ports.outputs.items():
                out.write(f'    port.out: {tensor_name}  group={binding.group}  count={binding.count}\n')

        # IO route
        io_route = getattr(inst, 'io_route', None) or getattr(inst.config, 'io_route', None)
        if io_route:
            for direction in ('inputs', 'outputs'):
                routes = io_route.get(direction, {})
                for tensor_name, mode in routes.items():
                    out.write(f'    io_route.{direction}: {tensor_name} = {mode}\n')

        # Key parameters (the resolved config dataclass)
        params = inst.config
        if params is not None and hasattr(params, '__dataclass_fields__'):
            _write_params(out, params)

        out.write('\n')


def _write_params(out: IO, params) -> None:
    """Write key fields from a variant's parameters dataclass."""
    fields = params.__dataclass_fields__
    skip = {'io_shapes'}  # too verbose
    for name in fields:
        if name in skip:
            continue
        val = getattr(params, name)
        if isinstance(val, dict) and len(str(val)) > 120:
            out.write(f'    param.{name}:\n')
            for k, v in val.items():
                out.write(f'      {k}: {v}\n')
        else:
            out.write(f'    param.{name} = {val}\n')


# ---------------------------------------------------------------------------
# Physical IR
# ---------------------------------------------------------------------------

def _write_physical_section(out: IO, ctx) -> None:
    physical = ctx.ir.physical

    has_placements = bool(physical.placements)
    has_plan = bool(physical.plan)
    if not has_placements and not has_plan:
        return

    out.write('\n--- Physical IR ---\n')

    # Placements
    if has_placements:
        out.write('\nPlacements:\n')
        for node_name, loc in physical.placements.items():
            out.write(f'  {node_name:<24s} col={loc.get("col")}  row={loc.get("row")}\n')

    # Memory plan state (intermediate — present between CollectMemoryEntries and MaterializeMemoryPlan)
    plan = physical.plan
    state = plan.get('_memory_plan_state')
    if isinstance(state, dict):
        entries = state.get('entries', [])
        if entries:
            out.write('\nMemory entries:\n')
            for entry in entries:
                _write_memory_entry(out, entry)

    # Buffers (final — present after MaterializeMemoryPlan)
    buffers = plan.get('buffers')
    if isinstance(buffers, list) and buffers:
        out.write('\nBuffers:\n')
        for buf in buffers:
            if isinstance(buf, dict):
                dim = buf.get('dimension', '?')
                ctype = buf.get('ctype', '?')
                n_writers = len(buf.get('writers', []))
                n_readers = len(buf.get('readers', []))
                tensor = buf.get('tensor', '?')
                out.write(f'  {tensor:<28s} dim={dim}  ctype={ctype}  '
                          f'writers={n_writers}  readers={n_readers}\n')
                for w in buf.get('writers', []):
                    src = w.get('source', '?')
                    tgt = w.get('target', '?')
                    desc = w.get('descriptor', {})
                    offset = desc.get('offset', '?')
                    out.write(f'    write: {src} -> {tgt}  offset={offset}\n')
                for r in buf.get('readers', []):
                    src = r.get('source', '?')
                    tgt = r.get('target', '?')
                    out.write(f'    read:  {src} -> {tgt}\n')
            else:
                out.write(f'  {buf}\n')

    out.write('\n')


def _endpoint_name(endpoint) -> str:
    """Name an EdgeEntry Endpoint without stringifying it.

    An Endpoint holds an OpNode, whose repr reaches its TensorVars, whose reprs reach
    THEIR producer/consumer OpNodes -- so str(endpoint) serializes the transitive
    closure of the graph. Once per entry that is gigabytes of dump and hours of wall
    clock. Only ever read named fields off these dataclasses.
    """
    if endpoint is None:
        return 'None'
    node = getattr(endpoint, 'node', None)
    return node.name if node is not None else 'graph_input'


def _write_memory_entry(out: IO, entry) -> None:
    """Write a single memory plan entry (see EdgeEntry in passes/transport/model.py)."""
    producer = getattr(entry, 'producer', None)
    unit = getattr(entry, 'unit', None)
    decision = getattr(entry, 'decision', None)

    parts = [f'  {getattr(entry, "logical_tensor", "?"):<24s}']
    parts.append(f'producer={_endpoint_name(producer)}({int(getattr(entry, "producer_port_count", 0))}p)')

    consumers = [_endpoint_name(getattr(c, 'consumer', None)) for c in getattr(entry, 'consumers', ())]
    if consumers:
        parts.append(f'consumers={consumers}')
    if getattr(entry, 'graph_output', False):
        parts.append('[graph_output]')
    if getattr(entry, 'graph_input', None) is not None:
        parts.append('[graph_input]')
    if decision is not None:
        parts.append(f'realization={decision.realization}')
    if unit is not None:
        parts.append(f'unit={unit.index + 1}/{unit.count} ports={list(unit.producer_ports)}->{list(unit.consumer_ports)}')
    out.write('  '.join(parts) + '\n')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_tensor(out, tv, label: str = '') -> None:
    shape_str = str(tuple(int(x) for x in tv.shape))
    prod = tv.producer.name if tv.producer else 'None'
    cons = [c.name for c in tv.consumers] if tv.consumers else []
    param = ' [param]' if tv.is_parameter else ''
    tag = f'  {label}' if label else ''
    out.write(
        f'  {tv.name:<24s} {shape_str:<20s} prec={format_precision(tv.precision):<20s} '
        f'producer={prod}{param}{tag}\n'
    )
    if cons:
        out.write(f'  {"":24s} {"":20s} consumers={cons}\n')


_METADATA_KEYS = (
    'layer_class', 'n_in', 'n_out', 'use_bias', 'activation',
    'softmax_axis', 'perm', 'source_layer',
)


def _write_metadata(out, node) -> None:
    parts = []
    for key in _METADATA_KEYS:
        val = node.metadata.get(key)
        if val is not None:
            parts.append(f'{key}={val}')
    if parts:
        out.write(f'    meta: {", ".join(parts)}\n')
