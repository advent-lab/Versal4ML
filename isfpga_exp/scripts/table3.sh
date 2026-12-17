#!/bin/bash
# Paper Table 3 (parallelism sweep of the 198K transformer, split PAPAP): 12 designs in row order; about 9 hours.
# Run alone or through isfpga_exp/run.sh:
#   ./isfpga_exp/scripts/table3.sh > isfpga_exp/scripts/table3.out 2>&1
# Each design is a build line and a board line ($DEPLOY) that appends to the same log
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

cd $TRANSFORMER || exit 1
python parallel_transformer_200k.py > transformer_200k_PAPAP_ln-1_sm-1.log 2>&1  # row 1, e2_vit_200k_H_rf1
python $DEPLOY transformer_200k_PAPAP_ln-1_sm-1/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_ln-1_sm-1 --timeout 120 >> transformer_200k_PAPAP_ln-1_sm-1.log 2>&1
python parallel_transformer_200k.py --ln-rf 2 --sm-rf 2 > transformer_200k_PAPAP_ln-2_sm-2.log 2>&1  # row 2, e2_vit_200k_H_rf2
python $DEPLOY transformer_200k_PAPAP_ln-2_sm-2/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_ln-2_sm-2 --timeout 120 >> transformer_200k_PAPAP_ln-2_sm-2.log 2>&1
python parallel_transformer_200k.py --ln-rf 4 --sm-rf 4 > transformer_200k_PAPAP_ln-4_sm-4.log 2>&1  # row 3, e2_vit_200k_H_rf4
python $DEPLOY transformer_200k_PAPAP_ln-4_sm-4/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_ln-4_sm-4 --timeout 120 >> transformer_200k_PAPAP_ln-4_sm-4.log 2>&1
python parallel_transformer_200k.py --ln-rf 8 --sm-rf 8 > transformer_200k_PAPAP_ln-8_sm-8.log 2>&1  # row 4, e2_vit_200k_H_rf8
python $DEPLOY transformer_200k_PAPAP_ln-8_sm-8/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_ln-8_sm-8 --timeout 120 >> transformer_200k_PAPAP_ln-8_sm-8.log 2>&1
python parallel_transformer_200k.py --ln-rf 1 --sm-rf 8 > transformer_200k_PAPAP_ln-1_sm-8.log 2>&1  # row 5, e2_vit_200k_H_ln1_sm8
python $DEPLOY transformer_200k_PAPAP_ln-1_sm-8/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_ln-1_sm-8 --timeout 120 >> transformer_200k_PAPAP_ln-1_sm-8.log 2>&1
python parallel_transformer_200k.py --ln-rf 8 --sm-rf 1 > transformer_200k_PAPAP_ln-8_sm-1.log 2>&1  # row 6, e2_vit_200k_H_ln8_sm1
python $DEPLOY transformer_200k_PAPAP_ln-8_sm-1/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_ln-8_sm-1 --timeout 120 >> transformer_200k_PAPAP_ln-8_sm-1.log 2>&1
python parallel_transformer_200k.py --qkv 4x1 --proj 2x4 --fc1 8x1 --fc2 2x8 > transformer_200k_PAPAP_qkv-4x1_proj-2x4_fc1-8x1_fc2-2x8_ln-1_sm-1.log 2>&1  # row 7, e2_vit_200k_H_c50av1
python $DEPLOY transformer_200k_PAPAP_qkv-4x1_proj-2x4_fc1-8x1_fc2-2x8_ln-1_sm-1/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_qkv-4x1_proj-2x4_fc1-8x1_fc2-2x8_ln-1_sm-1 --timeout 120 >> transformer_200k_PAPAP_qkv-4x1_proj-2x4_fc1-8x1_fc2-2x8_ln-1_sm-1.log 2>&1
python parallel_transformer_200k.py --qkv 4x1 --proj 2x8 --fc1 8x1 --fc2 2x8 --av 4x1 > transformer_200k_PAPAP_qkv-4x1_proj-2x8_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1.log 2>&1  # row 8, e2_vit_200k_H_c64p28
python $DEPLOY transformer_200k_PAPAP_qkv-4x1_proj-2x8_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_qkv-4x1_proj-2x8_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1 --timeout 120 >> transformer_200k_PAPAP_qkv-4x1_proj-2x8_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1.log 2>&1
python parallel_transformer_200k.py --qkv 4x1 --proj 4x4 --fc1 8x1 --fc2 2x8 --av 4x1 > transformer_200k_PAPAP_qkv-4x1_proj-4x4_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1.log 2>&1  # row 9, e2_vit_200k_H_c64p44
python $DEPLOY transformer_200k_PAPAP_qkv-4x1_proj-4x4_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_qkv-4x1_proj-4x4_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1 --timeout 120 >> transformer_200k_PAPAP_qkv-4x1_proj-4x4_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1.log 2>&1
python parallel_transformer_200k.py --qkv 8x1 --proj 4x2 --fc1 8x1 --fc2 4x4 --av 4x1 > transformer_200k_PAPAP_qkv-8x1_proj-4x2_fc1-8x1_fc2-4x4_av-4x1_ln-1_sm-1.log 2>&1  # row 10, e2_vit_200k_H_c68
python $DEPLOY transformer_200k_PAPAP_qkv-8x1_proj-4x2_fc1-8x1_fc2-4x4_av-4x1_ln-1_sm-1/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_qkv-8x1_proj-4x2_fc1-8x1_fc2-4x4_av-4x1_ln-1_sm-1 --timeout 120 >> transformer_200k_PAPAP_qkv-8x1_proj-4x2_fc1-8x1_fc2-4x4_av-4x1_ln-1_sm-1.log 2>&1
python parallel_transformer_200k.py --qkv 8x1 --proj 2x4 --fc1 8x1 --fc2 2x8 --av 4x1 > transformer_200k_PAPAP_qkv-8x1_proj-2x4_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1.log 2>&1  # row 11, e2_vit_200k_H_c68q8
python $DEPLOY transformer_200k_PAPAP_qkv-8x1_proj-2x4_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_qkv-8x1_proj-2x4_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1 --timeout 120 >> transformer_200k_PAPAP_qkv-8x1_proj-2x4_fc1-8x1_fc2-2x8_av-4x1_ln-1_sm-1.log 2>&1
python parallel_transformer_200k.py --qkv 8x1 --proj 2x8 --fc1 8x1 --fc2 4x8 --av 4x1 > transformer_200k_PAPAP_qkv-8x1_proj-2x8_fc1-8x1_fc2-4x8_av-4x1_ln-1_sm-1.log 2>&1  # row 12, e2_vit_200k_H_c92
python $DEPLOY transformer_200k_PAPAP_qkv-8x1_proj-2x8_fc1-8x1_fc2-4x8_av-4x1_ln-1_sm-1/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_qkv-8x1_proj-2x8_fc1-8x1_fc2-4x8_av-4x1_ln-1_sm-1 --timeout 120 >> transformer_200k_PAPAP_qkv-8x1_proj-2x8_fc1-8x1_fc2-4x8_av-4x1_ln-1_sm-1.log 2>&1
