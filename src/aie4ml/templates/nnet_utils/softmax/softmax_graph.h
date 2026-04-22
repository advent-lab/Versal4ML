// Copyright 2026 Advent Lab 

#pragma once
#include <adf.h>
#include "softmax.h"
#include "parameters.h"

using namespace adf;

template<typename ConfigT>
class softmax_graph : public graph {
public:
  static constexpr int      N_ELEMENTS = ConfigT::N_ELEMENTS;
  static constexpr unsigned CAS_NUM    = ConfigT::CAS_NUM;
  static constexpr unsigned CAS_LENGTH = ConfigT::CAS_LENGTH;

  using in_t  = typename ConfigT::data_t;
  using out_t = typename ConfigT::result_t;

  // Port arrays sized by CAS_LENGTH / CAS_NUM (both 1 for single-tile softmax).
  // Array form matches the interface expected by top_graph.h.jinja.
  input_port  in1[CAS_LENGTH];
  output_port out1[CAS_NUM];
  kernel kk;

  void place_graph(int COL_START, int ROW_START)
  {
    adf::location<adf::kernel>(kk) = adf::tile(COL_START, ROW_START);

    // Input buffer: ping-pong in the left-neighbour memory column.
    adf::location<adf::buffer>(kk.in[0]) = {
      adf::bank(COL_START - 1, ROW_START, 0),
      adf::bank(COL_START - 1, ROW_START, 2)
    };

    // Output buffer: ping-pong in the tile's own memory.
    adf::location<adf::buffer>(kk.out[0]) = {
      adf::bank(COL_START, ROW_START, 0),
      adf::bank(COL_START, ROW_START, 2)
    };

    adf::location<adf::stack>(kk) = adf::bank(COL_START, ROW_START, 1);
  }

  softmax_graph()
  {
    kk = kernel::create_object<softmax_kernel<ConfigT>>();
    source(kk)          = "softmax.cpp";
    runtime<ratio>(kk)  = 1.0;

    connect<>(in1[0], kk.in[0]);
    dimensions(kk.in[0]) = {N_ELEMENTS};

    connect<>(kk.out[0], out1[0]);
    dimensions(kk.out[0]) = {N_ELEMENTS};
  }
};
