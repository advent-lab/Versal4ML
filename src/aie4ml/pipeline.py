"""Core AIE compiler pipeline definition."""

from .passes import (
    ClassifyTransportEntries,
    CollectMemoryEntries,
    CompactBufferRank,
    DecomposeBatchedMatmul,
    ExcisePLNodes,
    FoldApplyAlpha,
    FoldBias,
    FoldScale,
    FoldViewOps,
    ForceFloatMode,
    FuseActivationCasts,
    LegalizeFanoutEntries,
    LegalizeMemtilePortLimits,
    MaterializeConcatBuffers,
    MaterializeMemoryPlan,
    PackKernelArtifacts,
    PlaceKernels,
    Resolve,
)

HLS4ML_FLOW_SPEC = (
    ('decompose_batched_matmul', DecomposeBatchedMatmul),
    ('force_float', ForceFloatMode),
    ('fold_apply_alpha', FoldApplyAlpha),
    ('fold_bias', FoldBias),
    ('fold_scale', FoldScale),
    ('fuse', FuseActivationCasts),
    ('fold_views', FoldViewOps),
    ('pl_excise', ExcisePLNodes),
    ('resolve', Resolve),
    ('pack', PackKernelArtifacts),
    ('materialize_concat', MaterializeConcatBuffers),
    ('memory_collect', CollectMemoryEntries),
    ('fanout_legalize', LegalizeFanoutEntries),
    ('transport_classify', ClassifyTransportEntries),
    ('placement', PlaceKernels),
    ('memtile_legalize', LegalizeMemtilePortLimits),
    ('memory_plan', MaterializeMemoryPlan),
    ('compact_batch', CompactBufferRank),
)

DEFAULT_PIPELINE = tuple(pass_cls for _, pass_cls in HLS4ML_FLOW_SPEC)
