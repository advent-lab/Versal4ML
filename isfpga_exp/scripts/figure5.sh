#!/bin/bash
# Paper Figure 5 (scaling with model size; all AIE, AIE-PL, all PL): 54 designs, 50 built (4 stop in code generation,
# as noted on their lines); about 38 hours.
# Run alone or through isfpga_exp/run.sh:
#   ./isfpga_exp/scripts/figure5.sh > isfpga_exp/scripts/figure5.out 2>&1
# Each design is a build line and a board line ($DEPLOY) that appends to the same log
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

cd $MLP || exit 1
python scaling_mlp.py 5k AAAAA                       > scaling_mlp_5k_AAAAA.log 2>&1                 # e3_mlp_5k_aie
python $DEPLOY scaling_mlp_5k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_mlp_5k_AAAAA --timeout 120 >> scaling_mlp_5k_AAAAA.log 2>&1
python scaling_mlp.py 10k AAAAA                      > scaling_mlp_10k_AAAAA.log 2>&1                # e3_mlp_10k_aie
python $DEPLOY scaling_mlp_10k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_mlp_10k_AAAAA --timeout 120 >> scaling_mlp_10k_AAAAA.log 2>&1
python scaling_mlp.py 25k AAAAA                      > scaling_mlp_25k_AAAAA.log 2>&1                # e3_mlp_25k_aie
python $DEPLOY scaling_mlp_25k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_mlp_25k_AAAAA --timeout 120 >> scaling_mlp_25k_AAAAA.log 2>&1
python scaling_mlp.py 50k AAAAA                      > scaling_mlp_50k_AAAAA.log 2>&1                # e3_mlp_50k_aie
python $DEPLOY scaling_mlp_50k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_mlp_50k_AAAAA --timeout 120 >> scaling_mlp_50k_AAAAA.log 2>&1
python scaling_mlp.py 100k AAAAA                     > scaling_mlp_100k_AAAAA.log 2>&1               # e3_mlp_100k_aie
python $DEPLOY scaling_mlp_100k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_mlp_100k_AAAAA --timeout 120 >> scaling_mlp_100k_AAAAA.log 2>&1
python scaling_mlp.py 250k AAAAA                     > scaling_mlp_250k_AAAAA.log 2>&1               # e3_mlp_250k_aie
python $DEPLOY scaling_mlp_250k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_mlp_250k_AAAAA --timeout 120 >> scaling_mlp_250k_AAAAA.log 2>&1
python scaling_mlp.py 500k AAAAA                     > scaling_mlp_500k_AAAAA.log 2>&1               # e3_mlp_500k_aie
python $DEPLOY scaling_mlp_500k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_mlp_500k_AAAAA --timeout 120 >> scaling_mlp_500k_AAAAA.log 2>&1
python scaling_mlp.py 750k AAAAA                     > scaling_mlp_750k_AAAAA.log 2>&1               # e3_mlp_750k_aie
python $DEPLOY scaling_mlp_750k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_mlp_750k_AAAAA --timeout 120 >> scaling_mlp_750k_AAAAA.log 2>&1
python scaling_mlp.py 1m AAAAA                       > scaling_mlp_1m_AAAAA.log 2>&1                 # e3_mlp_1m_aie
python $DEPLOY scaling_mlp_1m_AAAAA/proj/output/sd_card 5000 --out-dir scaling_mlp_1m_AAAAA --timeout 120 >> scaling_mlp_1m_AAAAA.log 2>&1
python scaling_mlp.py 5k AAAAP                       > scaling_mlp_5k_AAAAP.log 2>&1                 # e3_mlp_5k_hyb
python $DEPLOY scaling_mlp_5k_AAAAP/proj/output/sd_card 5000 --out-dir scaling_mlp_5k_AAAAP --timeout 120 >> scaling_mlp_5k_AAAAP.log 2>&1
python scaling_mlp.py 10k AAAAP                      > scaling_mlp_10k_AAAAP.log 2>&1                # e3_mlp_10k_hyb
python $DEPLOY scaling_mlp_10k_AAAAP/proj/output/sd_card 5000 --out-dir scaling_mlp_10k_AAAAP --timeout 120 >> scaling_mlp_10k_AAAAP.log 2>&1
python scaling_mlp.py 25k AAAAP                      > scaling_mlp_25k_AAAAP.log 2>&1                # e3_mlp_25k_hyb
python $DEPLOY scaling_mlp_25k_AAAAP/proj/output/sd_card 5000 --out-dir scaling_mlp_25k_AAAAP --timeout 120 >> scaling_mlp_25k_AAAAP.log 2>&1
python scaling_mlp.py 50k AAAAP                      > scaling_mlp_50k_AAAAP.log 2>&1                # e3_mlp_50k_hyb
python $DEPLOY scaling_mlp_50k_AAAAP/proj/output/sd_card 5000 --out-dir scaling_mlp_50k_AAAAP --timeout 120 >> scaling_mlp_50k_AAAAP.log 2>&1
python scaling_mlp.py 100k AAAAP                     > scaling_mlp_100k_AAAAP.log 2>&1               # e3_mlp_100k_hyb
python $DEPLOY scaling_mlp_100k_AAAAP/proj/output/sd_card 5000 --out-dir scaling_mlp_100k_AAAAP --timeout 120 >> scaling_mlp_100k_AAAAP.log 2>&1
python scaling_mlp.py 250k AAAAP --fc3 1x4           > scaling_mlp_250k_AAAAP_fc3-1x4.log 2>&1       # e3_mlp_250k_hyb
python $DEPLOY scaling_mlp_250k_AAAAP_fc3-1x4/proj/output/sd_card 5000 --out-dir scaling_mlp_250k_AAAAP_fc3-1x4 --timeout 120 >> scaling_mlp_250k_AAAAP_fc3-1x4.log 2>&1
python scaling_mlp.py 500k AAAAP --fc3 1x8           > scaling_mlp_500k_AAAAP_fc3-1x8.log 2>&1       # e3_mlp_500k_hyb
python $DEPLOY scaling_mlp_500k_AAAAP_fc3-1x8/proj/output/sd_card 5000 --out-dir scaling_mlp_500k_AAAAP_fc3-1x8 --timeout 120 >> scaling_mlp_500k_AAAAP_fc3-1x8.log 2>&1
python scaling_mlp.py 750k AAAAP --fc3 1x8           > scaling_mlp_750k_AAAAP_fc3-1x8.log 2>&1       # e3_mlp_750k_hyb
python $DEPLOY scaling_mlp_750k_AAAAP_fc3-1x8/proj/output/sd_card 5000 --out-dir scaling_mlp_750k_AAAAP_fc3-1x8 --timeout 120 >> scaling_mlp_750k_AAAAP_fc3-1x8.log 2>&1
python scaling_mlp.py 1m AAAAP --fc3 1x16            > scaling_mlp_1m_AAAAP_fc3-1x16.log 2>&1        # e3_mlp_1m_hyb
python $DEPLOY scaling_mlp_1m_AAAAP_fc3-1x16/proj/output/sd_card 5000 --out-dir scaling_mlp_1m_AAAAP_fc3-1x16 --timeout 120 >> scaling_mlp_1m_AAAAP_fc3-1x16.log 2>&1
python scaling_mlp.py 5k PPPPP --rf 4                > scaling_mlp_5k_PPPPP_rf-4.log 2>&1            # e3_mlp_5k_pl
python $DEPLOY scaling_mlp_5k_PPPPP_rf-4/proj/output/sd_card 5000 --out-dir scaling_mlp_5k_PPPPP_rf-4 --timeout 120 >> scaling_mlp_5k_PPPPP_rf-4.log 2>&1
python scaling_mlp.py 10k PPPPP --rf 8               > scaling_mlp_10k_PPPPP_rf-8.log 2>&1           # e3_mlp_10k_pl
python $DEPLOY scaling_mlp_10k_PPPPP_rf-8/proj/output/sd_card 5000 --out-dir scaling_mlp_10k_PPPPP_rf-8 --timeout 120 >> scaling_mlp_10k_PPPPP_rf-8.log 2>&1
python scaling_mlp.py 25k PPPPP --rf 32              > scaling_mlp_25k_PPPPP_rf-32.log 2>&1          # e3_mlp_25k_pl
python $DEPLOY scaling_mlp_25k_PPPPP_rf-32/proj/output/sd_card 5000 --out-dir scaling_mlp_25k_PPPPP_rf-32 --timeout 120 >> scaling_mlp_25k_PPPPP_rf-32.log 2>&1
python scaling_mlp.py 50k PPPPP --rf 64              > scaling_mlp_50k_PPPPP_rf-64.log 2>&1          # e3_mlp_50k_pl
python $DEPLOY scaling_mlp_50k_PPPPP_rf-64/proj/output/sd_card 5000 --out-dir scaling_mlp_50k_PPPPP_rf-64 --timeout 120 >> scaling_mlp_50k_PPPPP_rf-64.log 2>&1
python scaling_mlp.py 100k PPPPP --rf 128            > scaling_mlp_100k_PPPPP_rf-128.log 2>&1        # e3_mlp_100k_pl
python $DEPLOY scaling_mlp_100k_PPPPP_rf-128/proj/output/sd_card 5000 --out-dir scaling_mlp_100k_PPPPP_rf-128 --timeout 120 >> scaling_mlp_100k_PPPPP_rf-128.log 2>&1
python scaling_mlp.py 250k PPPPP --rf 256 --sm-rf 2  > scaling_mlp_250k_PPPPP_rf-256_sm-2.log 2>&1   # e3_mlp_250k_pl
python $DEPLOY scaling_mlp_250k_PPPPP_rf-256_sm-2/proj/output/sd_card 5000 --out-dir scaling_mlp_250k_PPPPP_rf-256_sm-2 --timeout 120 >> scaling_mlp_250k_PPPPP_rf-256_sm-2.log 2>&1
python scaling_mlp.py 500k PPPPP --rf 512 --sm-rf 2  > scaling_mlp_500k_PPPPP_rf-512_sm-2.log 2>&1   # e3_mlp_500k_pl
python $DEPLOY scaling_mlp_500k_PPPPP_rf-512_sm-2/proj/output/sd_card 5000 --out-dir scaling_mlp_500k_PPPPP_rf-512_sm-2 --timeout 120 >> scaling_mlp_500k_PPPPP_rf-512_sm-2.log 2>&1
python scaling_mlp.py 750k PPPPP --rf 1024 --sm-rf 2 > scaling_mlp_750k_PPPPP_rf-1024_sm-2.log 2>&1  # e3_mlp_750k_pl
python $DEPLOY scaling_mlp_750k_PPPPP_rf-1024_sm-2/proj/output/sd_card 5000 --out-dir scaling_mlp_750k_PPPPP_rf-1024_sm-2 --timeout 120 >> scaling_mlp_750k_PPPPP_rf-1024_sm-2.log 2>&1
python scaling_mlp.py 1m PPPPP --rf 1024 --sm-rf 4   > scaling_mlp_1m_PPPPP_rf-1024_sm-4.log 2>&1    # e3_mlp_1m_pl
python $DEPLOY scaling_mlp_1m_PPPPP_rf-1024_sm-4/proj/output/sd_card 5000 --out-dir scaling_mlp_1m_PPPPP_rf-1024_sm-4 --timeout 120 >> scaling_mlp_1m_PPPPP_rf-1024_sm-4.log 2>&1
cd $TRANSFORMER || exit 1
python scaling_transformer.py 12k AAAAA                      > scaling_transformer_12k_AAAAA.log 2>&1                # e3_vit_12k_aie
python $DEPLOY scaling_transformer_12k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_transformer_12k_AAAAA --timeout 120 >> scaling_transformer_12k_AAAAA.log 2>&1
python scaling_transformer.py 25k AAAAA                      > scaling_transformer_25k_AAAAA.log 2>&1                # e3_vit_25k_aie
python $DEPLOY scaling_transformer_25k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_transformer_25k_AAAAA --timeout 120 >> scaling_transformer_25k_AAAAA.log 2>&1
python scaling_transformer.py 50k AAAAA                      > scaling_transformer_50k_AAAAA.log 2>&1                # e3_vit_50k_aie
python $DEPLOY scaling_transformer_50k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_transformer_50k_AAAAA --timeout 120 >> scaling_transformer_50k_AAAAA.log 2>&1
python scaling_transformer.py 100k AAAAA                     > scaling_transformer_100k_AAAAA.log 2>&1               # e3_vit_100k_aie
python $DEPLOY scaling_transformer_100k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_transformer_100k_AAAAA --timeout 120 >> scaling_transformer_100k_AAAAA.log 2>&1
python scaling_transformer.py 200k AAAAA                     > scaling_transformer_200k_AAAAA.log 2>&1               # e3_vit_200k_aie
python $DEPLOY scaling_transformer_200k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_transformer_200k_AAAAA --timeout 120 >> scaling_transformer_200k_AAAAA.log 2>&1
python scaling_transformer.py 500k AAAAA                     > scaling_transformer_500k_AAAAA.log 2>&1               # e3_vit_500k_aie
python $DEPLOY scaling_transformer_500k_AAAAA/proj/output/sd_card 2500 --out-dir scaling_transformer_500k_AAAAA --timeout 120 >> scaling_transformer_500k_AAAAA.log 2>&1
python scaling_transformer.py 750k AAAAA                     > scaling_transformer_750k_AAAAA.log 2>&1               # e3_vit_750k_aie
python $DEPLOY scaling_transformer_750k_AAAAA/proj/output/sd_card 5000 --out-dir scaling_transformer_750k_AAAAA --timeout 120 >> scaling_transformer_750k_AAAAA.log 2>&1
python scaling_transformer.py 1m AAAAA                       > scaling_transformer_1m_AAAAA.log 2>&1                 # e3_vit_1m_aie
python $DEPLOY scaling_transformer_1m_AAAAA/proj/output/sd_card 5000 --out-dir scaling_transformer_1m_AAAAA --timeout 120 >> scaling_transformer_1m_AAAAA.log 2>&1
python scaling_transformer.py 12k PAPAP                      > scaling_transformer_12k_PAPAP.log 2>&1                # e3_vit_12k_hyb
python $DEPLOY scaling_transformer_12k_PAPAP/proj/output/sd_card 5000 --out-dir scaling_transformer_12k_PAPAP --timeout 120 >> scaling_transformer_12k_PAPAP.log 2>&1
python scaling_transformer.py 25k PAPAP                      > scaling_transformer_25k_PAPAP.log 2>&1                # e3_vit_25k_hyb
python $DEPLOY scaling_transformer_25k_PAPAP/proj/output/sd_card 5000 --out-dir scaling_transformer_25k_PAPAP --timeout 120 >> scaling_transformer_25k_PAPAP.log 2>&1
python scaling_transformer.py 50k PAPAP                      > scaling_transformer_50k_PAPAP.log 2>&1                # e3_vit_50k_hyb
python $DEPLOY scaling_transformer_50k_PAPAP/proj/output/sd_card 5000 --out-dir scaling_transformer_50k_PAPAP --timeout 120 >> scaling_transformer_50k_PAPAP.log 2>&1
python scaling_transformer.py 100k PAPAP                     > scaling_transformer_100k_PAPAP.log 2>&1               # e3_vit_100k_hyb
python $DEPLOY scaling_transformer_100k_PAPAP/proj/output/sd_card 5000 --out-dir scaling_transformer_100k_PAPAP --timeout 120 >> scaling_transformer_100k_PAPAP.log 2>&1
python scaling_transformer.py 200k PAPAP                     > scaling_transformer_200k_PAPAP.log 2>&1               # e3_vit_200k_hyb
python $DEPLOY scaling_transformer_200k_PAPAP/proj/output/sd_card 5000 --out-dir scaling_transformer_200k_PAPAP --timeout 120 >> scaling_transformer_200k_PAPAP.log 2>&1
python scaling_transformer.py 500k PAPAP --sm-rf 2           > scaling_transformer_500k_PAPAP_sm-2.log 2>&1          # e3_vit_500k_hyb; the earlier build stopped in code generation (a port slice overruns its buffer)
python $DEPLOY scaling_transformer_500k_PAPAP_sm-2/proj/output/sd_card 2500 --out-dir scaling_transformer_500k_PAPAP_sm-2 --timeout 120 >> scaling_transformer_500k_PAPAP_sm-2.log 2>&1
python scaling_transformer.py 750k PAPAP --sm-rf 4           > scaling_transformer_750k_PAPAP_sm-4.log 2>&1          # e3_vit_750k_hyb; the earlier build was stopped before the link: its PL kernels need 2,180 DSPs (164 %)
python $DEPLOY scaling_transformer_750k_PAPAP_sm-4/proj/output/sd_card 5000 --out-dir scaling_transformer_750k_PAPAP_sm-4 --timeout 120 >> scaling_transformer_750k_PAPAP_sm-4.log 2>&1
python scaling_transformer.py 12k AAPAA                      > scaling_transformer_12k_AAPAA.log 2>&1                # e3_vit_12k_hyb_sm
python $DEPLOY scaling_transformer_12k_AAPAA/proj/output/sd_card 5000 --out-dir scaling_transformer_12k_AAPAA --timeout 120 >> scaling_transformer_12k_AAPAA.log 2>&1
python scaling_transformer.py 25k AAPAA                      > scaling_transformer_25k_AAPAA.log 2>&1                # e3_vit_25k_hyb_sm
python $DEPLOY scaling_transformer_25k_AAPAA/proj/output/sd_card 5000 --out-dir scaling_transformer_25k_AAPAA --timeout 120 >> scaling_transformer_25k_AAPAA.log 2>&1
python scaling_transformer.py 50k AAPAA                      > scaling_transformer_50k_AAPAA.log 2>&1                # e3_vit_50k_hyb_sm
python $DEPLOY scaling_transformer_50k_AAPAA/proj/output/sd_card 5000 --out-dir scaling_transformer_50k_AAPAA --timeout 120 >> scaling_transformer_50k_AAPAA.log 2>&1
python scaling_transformer.py 100k AAPAA                     > scaling_transformer_100k_AAPAA.log 2>&1               # e3_vit_100k_hyb_sm
python $DEPLOY scaling_transformer_100k_AAPAA/proj/output/sd_card 5000 --out-dir scaling_transformer_100k_AAPAA --timeout 120 >> scaling_transformer_100k_AAPAA.log 2>&1
python scaling_transformer.py 200k AAPAA                     > scaling_transformer_200k_AAPAA.log 2>&1               # e3_vit_200k_hyb_sm
python $DEPLOY scaling_transformer_200k_AAPAA/proj/output/sd_card 5000 --out-dir scaling_transformer_200k_AAPAA --timeout 120 >> scaling_transformer_200k_AAPAA.log 2>&1
python scaling_transformer.py 500k AAPAA                     > scaling_transformer_500k_AAPAA.log 2>&1               # e3_vit_500k_hyb_sm; the earlier build was stopped before the link: 3,072 DSPs (234 %)
python $DEPLOY scaling_transformer_500k_AAPAA/proj/output/sd_card 2500 --out-dir scaling_transformer_500k_AAPAA --timeout 120 >> scaling_transformer_500k_AAPAA.log 2>&1
python scaling_transformer.py 750k AAPAA                     > scaling_transformer_750k_AAPAA.log 2>&1               # e3_vit_750k_hyb_sm
python $DEPLOY scaling_transformer_750k_AAPAA/proj/output/sd_card 5000 --out-dir scaling_transformer_750k_AAPAA --timeout 120 >> scaling_transformer_750k_AAPAA.log 2>&1
python scaling_transformer.py 1m AAPAA                       > scaling_transformer_1m_AAPAA.log 2>&1                 # e3_vit_1m_hyb_sm
python $DEPLOY scaling_transformer_1m_AAPAA/proj/output/sd_card 5000 --out-dir scaling_transformer_1m_AAPAA --timeout 120 >> scaling_transformer_1m_AAPAA.log 2>&1
python scaling_transformer.py 1m PAPAP                       > scaling_transformer_1m_PAPAP.log 2>&1                 # e3_vit_1m_hyb; the earlier build was stopped before the link: 3,844 DSPs (286 %)
python $DEPLOY scaling_transformer_1m_PAPAP/proj/output/sd_card 5000 --out-dir scaling_transformer_1m_PAPAP --timeout 120 >> scaling_transformer_1m_PAPAP.log 2>&1
python scaling_transformer.py 50k PPPPP --rf 64              > scaling_transformer_50k_PPPPP_rf-64.log 2>&1          # e3_vit_50k_pl; stops in code generation, as the earlier build did (EinsumDense: io_parallel only)
python scaling_transformer.py 100k PPPPP --rf 64             > scaling_transformer_100k_PPPPP_rf-64.log 2>&1         # e3_vit_100k_pl; stops in code generation, as the earlier build did (EinsumDense: io_parallel only)
python scaling_transformer.py 25k PPPPP --rf 64              > scaling_transformer_25k_PPPPP_rf-64.log 2>&1          # e3_vit_25k_pl; stops in code generation, as the earlier build did (EinsumDense: io_parallel only)
