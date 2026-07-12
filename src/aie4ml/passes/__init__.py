"""Optimizer passes specific to the AIE backend."""

from .base import AIEPass, run_aie_passes
from .compact_buffer_rank import CompactBufferRank
from .concat_materialize import MaterializeConcatBuffers
from .decompose_batched_matmul import DecomposeBatchedMatmul
from .decompose_mlp_rows import DecomposeMlpRows
from .fold_apply_alpha import FoldApplyAlpha
from .fold_output_scale import FoldOutputScale
from .fold_views import FoldViewOps
from .force_float_mode import ForceFloatMode
from .fuse_activation import FuseActivationCasts
from .pack import PackKernelArtifacts
from .placement import PlaceKernels
from .resolve import Resolve
from .transport import (
    BuildMemoryPlan,
    ClassifyTransportEntries,
    CollectMemoryEntries,
    LegalizeFanoutEntries,
    LegalizeMemtilePortLimits,
    MaterializeMemoryPlan,
    PlaceSharedBuffers,
)

__all__ = [
    'AIEPass',
    'run_aie_passes',
    'DecomposeBatchedMatmul',
    'DecomposeMlpRows',
    'FuseActivationCasts',
    'FoldApplyAlpha',
    'FoldOutputScale',
    'ForceFloatMode',
    'FoldViewOps',
    'CompactBufferRank',
    'LegalizeFanoutEntries',
    'LegalizeMemtilePortLimits',
    'MaterializeConcatBuffers',
    'Resolve',
    'PackKernelArtifacts',
    'PlaceKernels',
    'CollectMemoryEntries',
    'ClassifyTransportEntries',
    'MaterializeMemoryPlan',
    'BuildMemoryPlan',
    'PlaceSharedBuffers',
]
