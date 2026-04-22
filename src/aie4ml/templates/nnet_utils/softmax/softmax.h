// Copyright 2026 Advent Lab 

#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include "parameters.h"

using namespace adf;

template<typename ConfigT>
class softmax_kernel {
public:
  using in_t  = typename ConfigT::data_t;
  using out_t = typename ConfigT::result_t;

  void run(input_buffer<in_t>& ifm, output_buffer<out_t>& ofm);

  static void registerKernelClass() {
    REGISTER_FUNCTION(softmax_kernel::run);
  }
};
