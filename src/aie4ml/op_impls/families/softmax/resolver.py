from __future__ import annotations

from ....ir import input_tensor_for_role
from ...family_registry import FamilyResolver, family_resolver
from ...utils.io import view_shape


@family_resolver('softmax')
class SoftmaxFamilyResolver(FamilyResolver):
    op_type = 'softmax'

    def validate_structure(self, node, _device) -> None:
        in_tensor = input_tensor_for_role(node, 'lhs')
        out_tensor = node.outputs[0]
        in_shape = tuple(int(x) for x in view_shape(node, in_tensor, 'inputs'))
        out_shape = tuple(int(x) for x in view_shape(node, out_tensor, 'outputs'))
        if len(in_shape) < 2:
            raise ValueError(f'{node.name}: Softmax requires rank>=2 tensors, got {len(in_shape)}.')
        if in_shape != out_shape:
            raise ValueError(f'{node.name}: Softmax input/output shapes must match, got {in_shape} and {out_shape}.')
        axis = int(node.metadata.get('axis', -1))
        if axis < 0:
            axis += len(in_shape)
        if axis != len(in_shape) - 1:
            raise ValueError(f'{node.name}: only last-axis Softmax is supported; got axis={axis}.')

        full_inner = int(in_shape[-1])
        outer_prefix = int(math.prod(in_shape[:-2])) if len(in_shape) > 2 else 1
        full_outer = int(in_shape[-2])

        vec_size = softmax_vec_size(precision['lhs'], device)
        if full_inner % vec_size != 0:
            raise ValueError(
                f'{node.name}: softmax buffer stride {full_inner} must be a multiple of vec_size={vec_size}; '
                'pad the key axis to a multiple of vec_size before lowering.'
            )
        # The key axis is padded up to a vec_size multiple upstream; cols_valid is
        # the logical key count. The kernel masks the pad lanes [cols_valid, full_inner)
        # out of the max/sum and writes 0 for them, so attn·V's reduction over the
        # padded keys contributes nothing. Default: no padding (cols_valid == stride).
        cols_valid = int((directives or {}).get('cols_valid', full_inner))
        if cols_valid < 1 or cols_valid > full_inner:
            raise ValueError(
                f'{node.name}: cols_valid={cols_valid} must be in [1, {full_inner}] (softmax key stride).'
            )

        cas_length = int(parallel_cfg.get('cas_length', 1))
        if cas_length != 1:
            raise ValueError(f'{node.name}: HCCS Softmax requires cas_length=1, got {cas_length}.')

        requested_cas_num = parallel_cfg.get('cas_num')
        tiling = resolve_softmax_parallelism(
            outer_prefix=outer_prefix,
            last_outer=full_outer,
            full_inner=full_inner,
            elem_in_bytes=storage_bytes_for_spec(precision['lhs']),
            elem_out_bytes=storage_bytes_for_spec(precision['output']),
            device=device,
            requested_cas_num=int(requested_cas_num) if requested_cas_num is not None else None,
        )

        io_views = {}
        io_views[in_tensor.name] = build_tensor_view(
            node,
            in_tensor,
            'inputs',
            full_inner=full_inner,
            tile_inner=full_inner,
            tile_inner_raw=full_inner,
            full_outer=full_outer,
            tile_outer=tiling.tile_outer,
            tile_outer_raw=tiling.tile_outer,
        )
        io_views[out_tensor.name] = build_tensor_view(
            node,
            out_tensor,
            'outputs',
            full_inner=full_inner,
            tile_inner=full_inner,
            tile_inner_raw=full_inner,
            full_outer=full_outer,
            tile_outer=tiling.tile_outer,
            tile_outer_raw=tiling.tile_outer,
        )

        param_sets = infer_hccs_param_sets(hccs)
        if param_sets != 1:
            raise ValueError(
                f'{node.name}: fused multi-head HCCS Softmax with param_sets={param_sets} is not supported yet. '
                'Lower attention to one Softmax op per head so each kernel uses one static HCCS parameter set.'
            )

        return SoftmaxConfig(
            precision=precision,
            parallelism=SoftmaxParallelismConfig(cas_num=int(tiling.cas_num), cas_length=cas_length),
            param_sets=int(param_sets),
            vec_size=int(vec_size),
            cols_valid=int(cols_valid),
            inv_shift=int(hccs.get('inv_shift', DEFAULT_INV_SHIFT)),
            use_clb=bool(hccs.get('use_clb', False)),
            io_views=io_views,
            io_route=io_route,
            hccs=hccs,
        )

    def select_variant(self, config: SoftmaxConfig, generation: str):
        return _select_variant(self.op_type, config, generation)
