from __future__ import annotations

from ....aie_types import FloatIntent
from ....ir import input_tensor_for_role
from ...family_registry import family_resolver
from ...registry import select_variant as _select_variant
from ...utils import align_up, build_tensor_view, ceildiv
from ....ir.graph import STAGING_CONTRACTS
from ...utils.io import resolve_input_contract, view_shape
from ...utils.precision import (
    aie_rounding_token,
    infer_accumulator_tag,
    resolve_accumulator_output_shift,
    resolve_exact_storage_dtype,
    storage_bytes_for_spec,
)
from .common import elementwise_vec_size
from .config import AddConfig, ElementwiseParallelismConfig


@dataclass(frozen=True)
class ElementwiseTiling:
    cas_num: int
    tile_outer_raw: int
    full_outer: int
    tile_inner_raw: int
    tile_inner: int


def resolve_elementwise_parallelism(
    *,
    contract: str,
    outer_prefix: int,
    last_outer: int,
    raw_inner: int,
    full_inner: int,
    elem_bytes: int,
    device,
    requested_cas_num: int | None = None,
) -> ElementwiseTiling:
    """Resolve port tiling for an elementwise op.

    For 'outer' contract the ports partition the outer dimension; for 'inner'
    they partition the inner (feature) dimension.  Both must fit one bank per port.
    """
    max_rows = max(1, int(device.rows))
    bank_bytes = int(device.bank_mem_bytes)
    compacted_outer = int(outer_prefix) * int(last_outer)

    if contract == 'inner':
        if requested_cas_num is None:
            raise ValueError(
                f'{contract!r} contract requires port_count from the producer TensorContract; '
                'check that the producer op is resolved before this one.'
            )
        cas_num = int(requested_cas_num)
        if cas_num < 1 or cas_num > max_rows:
            raise ValueError(f'inner contract: cas_num={cas_num} invalid for rows={device.rows}.')
        if full_inner % cas_num != 0:
            raise ValueError(f'inner contract: full_inner={full_inner} must be divisible by cas_num={cas_num}.')
        tile_inner_raw = ceildiv(int(raw_inner), cas_num)
        tile_inner = int(full_inner) // cas_num
        tile_bytes = int(compacted_outer) * int(tile_inner) * max(1, int(elem_bytes))
        if tile_bytes > bank_bytes:
            raise ValueError(f'inner contract tile uses {tile_bytes}B, exceeds one {bank_bytes}B bank.')
        return ElementwiseTiling(
            cas_num=cas_num,
            tile_outer_raw=int(last_outer),
            full_outer=int(last_outer),
            tile_inner_raw=tile_inner_raw,
            tile_inner=tile_inner,
        )

    # 'outer' contract: search for a cas_num that fits one bank.
    cas_candidates = [int(requested_cas_num)] if requested_cas_num is not None else range(1, max_rows + 1)
    if requested_cas_num is not None:
        cas_num = int(requested_cas_num)
        if cas_num < 1 or cas_num > min(max_rows, int(last_outer)):
            raise ValueError(
                f'outer contract: cas_num={cas_num} invalid for ' f'last_outer={last_outer} and rows={device.rows}.'
            )
    for cas_num in cas_candidates:
        tile_outer_raw = ceildiv(int(last_outer), int(cas_num))
        full_outer = int(tile_outer_raw * cas_num)
        compacted_tile_outer = int(outer_prefix) * int(tile_outer_raw)
        tile_bytes = int(compacted_tile_outer) * int(full_inner) * max(1, int(elem_bytes))
        if tile_bytes <= bank_bytes:
            return ElementwiseTiling(
                cas_num=int(cas_num),
                tile_outer_raw=int(tile_outer_raw),
                full_outer=int(full_outer),
                tile_inner_raw=int(raw_inner),
                tile_inner=int(full_inner),
            )

    raise ValueError(
        f'outer contract: no legal parallelism fits one bank '
        f'(outer_prefix={outer_prefix}, last_outer={last_outer}, full_inner={full_inner}, '
        f'elem_bytes={elem_bytes}, rows={device.rows}, bank_bytes={bank_bytes}).'
    )


def _select_preserved_staging(
    tensor_names: tuple[str, str],
    input_contracts,
) -> tuple[tuple[dict, ...] | None, dict[str, str]]:
    primary_name = next((name for name in tensor_names if name in input_contracts), None)
    if primary_name is None:
        return None, {}

    primary = input_contracts[primary_name].port_staging
    patches = {
        name: 'memtile'
        for name in tensor_names
        if name in input_contracts and input_contracts[name].port_staging != primary
    }
    return primary, patches


@family_resolver('add')
class AddFamilyResolver(FamilyResolver):
    op_type = 'add'

    def validate_structure(self, node, _device) -> None:
        lhs_tensor = input_tensor_for_role(node, 'lhs')
        rhs_tensor = input_tensor_for_role(node, 'rhs')

        input_contracts = (directives or {}).get('input_contracts', {})
        staging_contract, conflict_patches = resolve_input_contract(
            input_contracts,
            [lhs_tensor.name, rhs_tensor.name],
        )
        preserved_staging, staging_patches = _select_preserved_staging(
            (lhs_tensor.name, rhs_tensor.name),
            input_contracts,
        )

        # Explicit contract override. By default the add adopts its LHS producer's
        # contract, which for a Dense LHS means 'inner' (ports partition the feature
        # axis). A row (token) decomposition downstream needs the add's output ports to
        # partition the TOKEN axis instead, which no producer will ever hand it. Forcing
        # 'outer' re-stages every mismatched input through a memtile (the same patch
        # resolve_input_contract already emits for a natural conflict) and drops the
        # preserved staging -- a re-tiled input cannot keep its producer's port layout,
        # so cas_num falls back to the parallelism directive.
        forced_contract = (directives or {}).get('staging_contract')
        if forced_contract is not None:
            forced = str(forced_contract)
            if forced not in STAGING_CONTRACTS:
                raise ValueError(
                    f'{node.name}: staging_contract={forced!r} is not one of {sorted(STAGING_CONTRACTS)}.'
                )
            if forced != staging_contract:
                conflict_patches = {
                    name: 'memtile'
                    for name in (lhs_tensor.name, rhs_tensor.name)
                    if name in input_contracts and input_contracts[name].contract != forced
                }
                staging_patches = {}
                preserved_staging = None
                staging_contract = forced
        route_patches = dict(conflict_patches)
        route_patches.update(staging_patches)
        if route_patches:
            inputs_route = dict(io_route.get('inputs', {}))
            inputs_route.update(route_patches)
            io_route = dict(io_route)
            io_route['inputs'] = inputs_route

        lhs_shape = tuple(int(x) for x in view_shape(node, lhs_tensor, 'inputs'))
        rhs_shape = tuple(int(x) for x in view_shape(node, rhs_tensor, 'inputs'))
        if len(lhs_shape) < 2:
            raise ValueError(f'{node.name}: elementwise Add requires rank>=2, got {len(lhs_shape)}.')
        if lhs_shape != rhs_shape:
            raise ValueError(
                f'{node.name}: elementwise Add requires exact-shape inputs, got {lhs_shape} and {rhs_shape}.'
            )
        tensors = (lhs_tensor, rhs_tensor, node.outputs[0])
        if any(isinstance(t.precision, FloatIntent) for t in tensors):
            if not all(isinstance(t.precision, FloatIntent) for t in tensors):
                raise ValueError(f'{node.name}: elementwise Add requires lhs/rhs/output to share float precision.')
        precision_lhs = resolve_exact_storage_dtype(lhs_tensor.precision, namespace='lhs', layer_name=node.name)
        precision_rhs = resolve_exact_storage_dtype(rhs_tensor.precision, namespace='rhs', layer_name=node.name)
        precision_out = resolve_exact_storage_dtype(node.outputs[0].precision, namespace='output', layer_name=node.name)
        if precision_lhs != precision_rhs or precision_lhs != precision_out:
            raise ValueError(f'{node.name}: elementwise Add requires lhs/rhs/output to use the same storage type.')
