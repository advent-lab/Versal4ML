// Copyright 2025 D. Danopoulos, aie4ml
// SPDX-License-Identifier: Apache-2.0

#include "layer_norm.h"

using namespace adf;

template <typename ConfigT>
layernorm_i8<ConfigT>::layernorm_i8()
    : layernorm_base<ConfigT>()
{}

template <typename ConfigT>
inline __attribute__((always_inline))
int32_t layernorm_i8<ConfigT>::isqrt_q15(int32_t var)
{
    if (var <= 0) return (1 << NORM_SHIFT);

    if constexpr (ConfigT::USE_AIE_INVSQRT) {
        const float inv_f = aie::invsqrt((float)var);
        int32_t q15 = (int32_t)(inv_f * (float)(1 << NORM_SHIFT) + 0.5f);
        if (q15 > (1 << NORM_SHIFT)) q15 = (1 << NORM_SHIFT);
        if (q15 < 0) q15 = 0;
        return q15;
    } else {
        const int lz = clb(var);
        const int k  = 31 - lz;
        const int m  = k >> 1;

        uint32_t mant_q16;
        if (k >= 16) {
            mant_q16 = ((uint32_t)var) >> (k - 16);
        } else {
            mant_q16 = ((uint32_t)var) << (16 - k);
        }

        int idx = (int)((mant_q16 - (1u << 16)) >> 10);
        if (idx > 63) idx = 63;

        const uint16_t seed_u16 = (k & 1)
            ? invsqrt_seed_odd_lut[idx]
            : invsqrt_seed_even_lut[idx];

        int32_t x = ((int32_t)seed_u16) >> m;

        if constexpr (ConfigT::ISQRT_NR_ITERS >= 1) {
            const int32_t x2_q15 = (int32_t)(((int64_t)x * (int64_t)x) >> NORM_SHIFT);
            const int32_t t    = var * x2_q15;
            const int32_t corr = (3 * (1 << NORM_SHIFT)) - t;
            x = (int32_t)(((int64_t)x * (int64_t)corr) >> 16);
        }

        if constexpr (ConfigT::ISQRT_NR_ITERS >= 2) {
            const int32_t x2_q15 = (int32_t)(((int64_t)x * (int64_t)x) >> NORM_SHIFT);
            const int32_t t    = var * x2_q15;
            const int32_t corr = (3 * (1 << NORM_SHIFT)) - t;
            x = (int32_t)(((int64_t)x * (int64_t)corr) >> 16);
        }

        return x;
    }
}

template <typename ConfigT>
inline __attribute__((always_inline))
void layernorm_i8<ConfigT>::layernorm_row(
    const in_t*    __restrict in_ptr,
          out_t*   __restrict out_ptr,
    const int16_t* __restrict gamma_ptr,
    const int16_t* __restrict beta_ptr)
{
  if constexpr (sizeof(in_t) == 1) {
    auto vin_it = aie::cbegin_vector<VEC>(in_ptr);

    const aie::vector<int8, VEC> ones8 = aie::broadcast<int8, VEC>(1);
    aie::accum<acc32, VEC> acc_sum = aie::zeros<acc32, VEC>();
    aie::accum<acc32, VEC> acc_sq  = aie::zeros<acc32, VEC>();

    for (int i = 0; i < VECS; ++i)
        chess_prepare_for_pipelining
        chess_loop_range(VECS, VECS)
    {
        const aie::vector<int8, VEC> vx = *vin_it++;
        acc_sum = aie::mac(acc_sum, vx, ones8);
        acc_sq  = aie::mac_square(acc_sq,  vx);
    }

    const int32_t sum_x  = aie::reduce_add(acc_sum.template to_vector<int32>(0));
    const int32_t sum_sq = aie::reduce_add(acc_sq .template to_vector<int32>(0));

    const int32_t mu = floor_div_cols(sum_x + (COLS >> 1));

    // Numerically stable: sum((x-mu)^2) = sum_sq - 2*mu*sum_x + N*mu^2, then /N.
    // The naive formula (sum_sq/N - mu^2) has catastrophic cancellation for shifted
    // inputs: both floor-divisions accumulate independently, giving up to 2*|mu|
    // units of variance error.
    //
    // Fits in int32: resolver enforces COLS*1B <= bank_bytes
    // (16 KiB), so |sum_sq|, |2*mu*sum_x|, |COLS*mu*mu| each stay under ~512M.
    // Worst-case partial sum < 1B, well below int32 max (2.1B).
    const int32_t centered_sq = sum_sq - 2 * mu * sum_x + COLS * mu * mu;
    int32_t var = (centered_sq <= 0) ? 0 : (centered_sq / COLS);

    const int32_t inv_std   = isqrt_q15(var + (int32_t)ConfigT::EPS_Q0);
    const int16_t inv_std16 = (int16_t)std::min((int32_t)32767, inv_std);
    const aie::vector<int16, VEC> inv_std_vec = aie::broadcast<int16, VEC>(inv_std16);
    const aie::vector<int16, VEC> mu_vec      = aie::broadcast<int16, VEC>((int16_t)mu);

    auto vgamma_it = aie::cbegin_vector<VEC>(gamma_ptr);
    auto vbeta_it  = aie::cbegin_vector<VEC>(beta_ptr);
    vin_it = aie::cbegin_vector<VEC>(in_ptr);
    auto vout_it = aie::begin_vector<VEC>(out_ptr);

    for (int i = 0; i < VECS; ++i)
        chess_prepare_for_pipelining
        chess_loop_range(VECS, VECS)
    {
        const aie::vector<int8,  VEC> vx      = *vin_it++;
        const aie::vector<int16, VEC> gamma_v = *vgamma_it++;
        const aie::vector<int16, VEC> beta_v  = *vbeta_it++;

        const aie::vector<int16, VEC> vd16 =
            aie::sub(aie::from_vector<acc32>(vx), mu_vec)
                .template to_vector<int16>(0);

        const aie::accum<acc32, VEC> acc_fs  = aie::mul(inv_std_vec, gamma_v);
        const aie::vector<int16, VEC> fscale = acc_fs.template to_vector<int16>(GAMMA_SHIFT);

        aie::accum<acc32, VEC> acc_out = aie::mul(vd16, fscale);
        acc_out = aie::add(acc_out, beta_v);

        *vout_it++ = acc_out.template to_vector<out_t>(NORM_SHIFT - OUT_SHIFT);
    }
  } else {
    // int16 residual input. Same fixed-point math as int8 (the input frac cancels:
    // inv_std = 2^15/sqrt(var_raw) scales as 2^-frac, (x-mu) as 2^frac, product always 2^15).
    // Wider intermediates: sum_sq int64, (x-mu) int32. 
    // NOTE: **Scalar for x86sim/verification**
    // correctness; vectorize for hardware once accuracy is proven.
    int32_t sum_x = 0;
    int64_t sum_sq = 0;
    for (int c = 0; c < COLS; ++c) {
        const int32_t x = (int32_t)in_ptr[c];
        sum_x  += x;
        sum_sq += (int64_t)x * (int64_t)x;
    }
    const int32_t mu = floor_div_cols(sum_x + (COLS >> 1));
    const int64_t centered_sq = sum_sq - (int64_t)2 * mu * sum_x + (int64_t)COLS * mu * mu;
    const int32_t var = (centered_sq <= 0) ? 0 : (int32_t)(centered_sq / COLS);
    const int32_t inv_std   = isqrt_q15(var + (int32_t)ConfigT::EPS_Q0);
    const int32_t inv_std16 = std::min((int32_t)32767, inv_std);
    const int     shift = NORM_SHIFT - OUT_SHIFT;
    const int64_t half  = (shift > 0) ? ((int64_t)1 << (shift - 1)) : (int64_t)0;
    for (int c = 0; c < COLS; ++c) {
        const int32_t vd     = (int32_t)in_ptr[c] - mu;
        const int32_t fscale = (inv_std16 * (int32_t)gamma_ptr[c]) >> GAMMA_SHIFT;  // Q15
        const int64_t acc    = (int64_t)vd * (int64_t)fscale + (int64_t)beta_ptr[c]; // beta Q15
        int32_t o = (int32_t)((acc + half) >> shift);
        if (o > 127) o = 127; else if (o < -128) o = -128;
        out_ptr[c] = (out_t)o;
    }
  }
}

template <typename ConfigT>
void layernorm_i8<ConfigT>::run(input_buffer<in_t>&    in,
                                 const int16_t (&gamma)[COLS],
                                 const int16_t (&beta)[COLS],
                                 output_buffer<out_t>&  out)
{
    const in_t*    __restrict in_ptr    = in.data();
          out_t*   __restrict out_ptr   = out.data();
    const int16_t* __restrict gamma_ptr = gamma;
    const int16_t* __restrict beta_ptr  = beta;

    for (int row = 0; row < ROWS; ++row) {
        layernorm_row(in_ptr  + row * COLS,
                      out_ptr + row * COLS,
                      gamma_ptr,
                      beta_ptr);
    }
}
