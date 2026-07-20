from __future__ import annotations

import math

from ....ir import input_tensor_for_role
from ...family_registry import FamilyResolver, family_resolver
from ...utils.io import view_shape


@family_resolver('layer_norm')
class LayerNormFamilyResolver(FamilyResolver):
    op_type = 'layer_norm'

    def validate_structure(self, node, _device) -> None:
        in_tensor = input_tensor_for_role(node, 'lhs')
        gamma_tensor = input_tensor_for_role(node, 'gamma')
        beta_tensor = input_tensor_for_role(node, 'beta')
        in_shape = tuple(int(x) for x in view_shape(node, in_tensor, 'inputs'))
        if len(in_shape) < 2:
            raise ValueError(f'{node.name}: LayerNorm requires rank>=2 input, got {len(in_shape)}.')
        axis = int(node.metadata.get('axis', -1))
        if axis < 0:
            axis += len(in_shape)
        if axis != len(in_shape) - 1:
            raise ValueError(f'{node.name}: integer LayerNorm only supports last-axis normalization; got axis={axis}.')
        full_inner = int(in_shape[-1])
        for role, tensor in (('gamma', gamma_tensor), ('beta', beta_tensor)):
            if not tensor.is_parameter:
                raise ValueError(f'{node.name}: LayerNorm {role} must be a constant parameter tensor.')
            param_elems = int(math.prod(tuple(int(x) for x in tensor.shape)))
            if param_elems != full_inner:
                raise ValueError(
                    f'{node.name}: LayerNorm {role} length {param_elems} must match full_inner={full_inner}.'
                )

        vec_size = layernorm_vec_size(precision['lhs'], device)
        if full_inner % vec_size != 0:
            raise ValueError(
                f'{node.name}: full_inner={full_inner} must be a multiple of vec_size={vec_size}; '
                'pad the inner dimension before LayerNorm.'
            )
        if full_inner <= 0:
            raise ValueError(f'{node.name}: full_inner={full_inner} must be positive.')

        in_contract = input_contracts.get(in_tensor.name)
        parallel_cfg = (directives or {}).get('parallelism', {}) or {}
        cas_length = int(parallel_cfg.get('cas_length', 1))
        if cas_length != 1:
            raise ValueError(f'{node.name}: integer LayerNorm requires cas_length=1, got {cas_length}.')
        # Prefer the user override; otherwise reuse producer's cas_num when its
        # contract matches ours so direct transport stays legal. With a mismatched
        # producer contract (e.g. Dense 'inner') transport_classify will insert a
        # memtile automatically and cas_num is free.
        if parallel_cfg.get('cas_num') is not None:
            requested_cas_num = int(parallel_cfg['cas_num'])
        elif in_contract is not None and in_contract.contract == 'outer':
            requested_cas_num = len(in_contract.port_staging)
        else:
            requested_cas_num = None

        tiling = resolve_layernorm_parallelism(
            outer_prefix=outer_prefix,
            last_outer=last_outer,
            full_inner=full_inner,
            elem_in_bytes=storage_bytes_for_spec(precision['lhs']),
            elem_out_bytes=storage_bytes_for_spec(precision['output']),
            gamma_bytes=storage_bytes_for_spec(precision['gamma']),
            beta_bytes=storage_bytes_for_spec(precision['beta']),
            device=device,
            requested_cas_num=requested_cas_num,
        )

        tile_outer = tiling.tile_outer
        compacted_tile_outer = int(outer_prefix) * int(tile_outer)
        tile_inner = full_inner

        io_views = {}
        io_views[in_tensor.name] = build_tensor_view(
            node,
            in_tensor,
            'inputs',
            full_inner=full_inner,
            tile_inner=tile_inner,
            tile_inner_raw=tile_inner,
            full_outer=last_outer,
            tile_outer=tile_outer,
            tile_outer_raw=tile_outer,
        )
        io_views[out_tensor.name] = build_tensor_view(
            node,
            out_tensor,
            'outputs',
            full_inner=full_inner,
            tile_inner=tile_inner,
            tile_inner_raw=tile_inner,
            full_outer=last_outer,
            tile_outer=tile_outer,
            tile_outer_raw=tile_outer,
        )

        out_intent = to_quant_intent(out_tensor.precision)
        out_shift = int(out_intent.frac)
        if out_shift < 0 or out_shift > 15:
            raise ValueError(
                f'{node.name}: output frac={out_shift} must be in [0, 15]; '
                'integer LayerNorm cannot left-shift the accumulator or exceed NORM_SHIFT=15.'
            )

        rounding_mode = aie_rounding_token(precision['output'])
        eps_q0 = _resolve_eps_q0(node.name, node.metadata, int(precision['lhs'].frac))

        return LayerNormConfig(
            precision=precision,
            parallelism=LayerNormParallelismConfig(cas_num=int(tiling.cas_num), cas_length=cas_length),
            rows=int(compacted_tile_outer),
            cols=int(full_inner),
            vec_size=int(vec_size),
            gamma_shift=int(GAMMA_FRAC_BITS),
            out_shift=int(out_shift),
            eps_q0=int(eps_q0),
            isqrt_nr_iters=int(DEFAULT_ISQRT_NR_ITERS),
            use_aie_invsqrt=bool(DEFAULT_USE_AIE_INVSQRT),
            rounding_mode=rounding_mode,
            io_views=io_views,
            io_route=io_route,
        )

    def select_variant(self, config: LayerNormConfig, generation: str):
        return _select_variant(self.op_type, config, generation)
