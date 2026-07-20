"""Integer LayerNorm kernel tests.

The kernel divides row sums by the feature dimension (COLS). It used to require
COLS to be a power of two (it divided with a `>> LOG2_COLS` shift); the divisor is
now `COLS` directly, so non-power-of-two feature dims (e.g. ViT-Tiny's 192) are
supported. These tests cover both a power-of-two dim (128) and a non-power-of-two
dim (192, 320) so a regression to shift-based division is caught.
"""
import os
from pathlib import Path

import pytest


def _require_vitis():
    if 'XILINX_VITIS' not in os.environ:
        pytest.skip('AMD Vitis not found (XILINX_VITIS not set)')


def _imports():
    np = pytest.importorskip('numpy')
    hls4ml = pytest.importorskip('hls4ml')
    keras = pytest.importorskip('keras')
    qkeras = pytest.importorskip('qkeras')
    return np, hls4ml, keras, qkeras


def _build_layernorm_model(qkeras, keras, rows, cols):
    import numpy as np
    from keras.models import Model
    from keras.layers import Input, LayerNormalization
    from qkeras import QActivation, quantized_bits

    aq = quantized_bits(8, 2)  # frac 5, scale 2^-5

    inp = Input(batch_shape=(1, rows, cols), name='inp')
    x = QActivation(aq, name='in_q')(inp)
    x = LayerNormalization(epsilon=2**-10, name='ln')(x)
    out = QActivation(aq, name='out_q')(x)
    model = Model(inp, out)

    rng = np.random.default_rng(0)
    gamma = rng.uniform(0.5, 1.5, size=(cols,)).astype('float32')
    beta = rng.uniform(-0.5, 0.5, size=(cols,)).astype('float32')
    model.get_layer('ln').set_weights([gamma, beta])
    model.compile(optimizer='adam', loss='mse')
    return model


def _make_aie_layernorm(tmp_path, rows, cols):
    np, hls4ml, keras, qkeras = _imports()
    model = _build_layernorm_model(qkeras, keras, rows, cols)

    cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
    cfg.setdefault('LayerName', {}).setdefault('ln', {})
    # int8 storage so epsilon 2**-10 is representable; single core keeps the tile
    # within one bank and avoids memtile port pressure.
    cfg['LayerName']['ln'].setdefault('Precision', {})['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
    # cas_num auto-resolves (cols=320 at 64 rows needs 2 cores to fit a 16 KB bank);
    # LayerNorm requires cas_length=1.
    cfg['LayerName']['ln']['cas_length'] = 1

    outdir = tmp_path / f'aie_layernorm_r{rows}_c{cols}'
    aie_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=cfg,
        output_dir=str(outdir),
        backend='aie',
        project_name='proj_aie',
        batch_size=1,
        iterations=1,
    )
    return model, aie_model


# 128 = power of two (unchanged path); 192, 320 = non-power-of-two (the new path).
COLS_LIST = [128, 192, 320]


@pytest.mark.aie_ir
@pytest.mark.parametrize('cols', COLS_LIST)
def test_layernorm_conversion_nonpow2(tmp_path: Path, cols):
    """Conversion + lowering must succeed for non-power-of-two feature dims. No Vitis."""
    _model, aie_model = _make_aie_layernorm(tmp_path, rows=64, cols=cols)
    assert aie_model is not None
    aie_model.write()


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
@pytest.mark.parametrize('cols', COLS_LIST)
def test_layernorm_x86_matches_keras(tmp_path: Path, cols):
    """x86 sim must match Keras float LayerNorm to within a couple of int8 LSBs.

    Catches the shift-based-division regression: at cols=192 the old kernel divided
    by 128, giving ~16 LSB error (vs the ~2 LSB quantization floor here).
    """
    _require_vitis()
    np, _hls4ml, _keras, _qkeras = _imports()

    rows = 64
    model, aie_model = _make_aie_layernorm(tmp_path, rows=rows, cols=cols)
    aie_model.compile()

    rng = np.random.default_rng(1)
    x = rng.uniform(-2.0, 2.0, size=(1, rows, cols)).astype('float32')

    y_ref = model.predict(x, verbose=0)
    y_aie = np.asarray(aie_model.predict(x, simulator='x86')).reshape(-1, rows, cols)[:1]

    assert y_ref.shape == y_aie.shape
    lsb = 2.0 ** -5
    max_err_lsb = float(np.max(np.abs(y_ref - y_aie))) / lsb
    assert max_err_lsb <= 2.0, f'cols={cols}: max error {max_err_lsb:.2f} LSB exceeds 2 LSB'
