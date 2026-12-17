#!/bin/bash
# Versal4ML paper's results (set BOARD_IP in scripts/common.sh first)
#   ./isfpga_exp/run.sh > isfpga_exp/run.out 2>&1

cd "$(dirname "$0")/scripts" || exit 1
./table2.sh
./table3.sh
./table4.sh
./figure5.sh
./figure6.sh
