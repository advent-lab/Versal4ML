#!/bin/bash
# Paper Table 2 (partitioning; MLP 263K at batch 256, transformer 198K): 10 designs, 9 built; about 7 hours.
# Run alone or through isfpga_exp/run.sh:
#   ./isfpga_exp/scripts/table2.sh > isfpga_exp/scripts/table2.out 2>&1
# Each design is a build line and a board line ($DEPLOY) that appends to the same log
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

cd $MLP || exit 1
python partition_mlp_250k.py AAAAA       > mlp_250k_AAAAA.log 2>&1              # e1_mlp_250k_b256_c1_AAAAA
python $DEPLOY mlp_250k_AAAAA/proj/output/sd_card 2500 --out-dir mlp_250k_AAAAA --timeout 120 >> mlp_250k_AAAAA.log 2>&1
python partition_mlp_250k.py AAAAP       > mlp_250k_AAAAP.log 2>&1              # e1_mlp_250k_b256_c2_AAAAP
python $DEPLOY mlp_250k_AAAAP/proj/output/sd_card 2500 --out-dir mlp_250k_AAAAP --timeout 120 >> mlp_250k_AAAAP.log 2>&1
python partition_mlp_250k.py AAAPP 2048  > mlp_250k_AAAPP_rf2048.log 2>&1       # e1_mlp_250k_b256_c3_AAAPP_rf2048
python $DEPLOY mlp_250k_AAAPP_rf2048/proj/output/sd_card 2500 --out-dir mlp_250k_AAAPP_rf2048 --timeout 120 >> mlp_250k_AAAPP_rf2048.log 2>&1
python partition_mlp_250k.py APPAA 512   > mlp_250k_APPAA_rf512.log 2>&1        # e1_mlp_250k_b256_c4_APPAA_rf512
python $DEPLOY mlp_250k_APPAA_rf512/proj/output/sd_card 2500 --out-dir mlp_250k_APPAA_rf512 --timeout 120 >> mlp_250k_APPAA_rf512.log 2>&1
python partition_mlp_250k.py PPPPP 256   > mlp_250k_PPPPP_rf256.log 2>&1        # e1_mlp_250k_b256_c6_PPPPP
python $DEPLOY mlp_250k_PPPPP_rf256/proj/output/sd_card 2500 --out-dir mlp_250k_PPPPP_rf256 --timeout 120 >> mlp_250k_PPPPP_rf256.log 2>&1
cd $TRANSFORMER || exit 1
python partition_transformer_200k.py AAAAA       > transformer_200k_AAAAA.log 2>&1              # e1_vit_200k_t1_AAAAA
python $DEPLOY transformer_200k_AAAAA/proj/output/sd_card 5000 --out-dir transformer_200k_AAAAA --timeout 120 >> transformer_200k_AAAAA.log 2>&1
python partition_transformer_200k.py AAPAA       > transformer_200k_AAPAA.log 2>&1              # e1_vit_200k_t2_AAPAA
python $DEPLOY transformer_200k_AAPAA/proj/output/sd_card 5000 --out-dir transformer_200k_AAPAA --timeout 120 >> transformer_200k_AAPAA.log 2>&1
python partition_transformer_200k.py AAPAP       > transformer_200k_AAPAP.log 2>&1              # e1_vit_200k_t7_AAPAP
python $DEPLOY transformer_200k_AAPAP/proj/output/sd_card 5000 --out-dir transformer_200k_AAPAP --timeout 120 >> transformer_200k_AAPAP.log 2>&1
python partition_transformer_200k.py PAPAP 8     > transformer_200k_PAPAP_rf8.log 2>&1          # e1_vit_200k_t8_PAPAP; LN/SM reuse factor 8, as in the paper
python $DEPLOY transformer_200k_PAPAP_rf8/proj/output/sd_card 5000 --out-dir transformer_200k_PAPAP_rf8 --timeout 120 >> transformer_200k_PAPAP_rf8.log 2>&1
python partition_transformer_200k.py PPPPP 64    > transformer_200k_PPPPP_rf64.log 2>&1         # e1_vit_200k_t9_PPPPP; stops in code generation, as the earlier build did (EinsumDense: io_parallel only)
