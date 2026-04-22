// Copyright 2026 Advent Lab 
//
// Dummy kernel for softmax
// Replace this file with a real int8 softmax implementation once the
// pipeline is validated end-to-end.

#include "softmax.h"
using namespace adf;

template<typename ConfigT>
void softmax_kernel<ConfigT>::run(input_buffer<in_t>& ifm, output_buffer<out_t>& ofm)
{
  static constexpr int N = ConfigT::N_ELEMENTS;
  static_assert(N % 16 == 0, "N_ELEMENTS must be a multiple of 16 for AIE vector processing");

  const in_t* __restrict pIn  = ifm.data();
  out_t*      __restrict pOut = ofm.data();

  // Element-wise identity: output[i] = input[i].
  // Processes 16 int8 elements per cycle using AIE vector loads/stores.
  for (int i = 0; i < N / 16; i++)
    chess_prepare_for_pipelining
  {
    auto v = aie::load_v<16>(pIn);
    pIn += 16;
    aie::store_v(pOut, v);
    pOut += 16;
  }
}
