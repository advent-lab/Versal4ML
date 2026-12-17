#!/bin/bash
# Paper Table 4 (real-world networks): 12 designs in the paper's order, default parallelism; about 9 hours.
# Run alone or through isfpga_exp/run.sh:
#   ./isfpga_exp/scripts/table4.sh > isfpga_exp/scripts/table4.out 2>&1
# Each design is a build line and a board line ($DEPLOY) that appends to the same log
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

cd $REAL || exit 1
python real_jsc_m.py              > jsc_m.log 2>&1
python $DEPLOY jsc_m/proj/output/sd_card 5000 --out-dir jsc_m --timeout 120 >> jsc_m.log 2>&1
python real_vae.py                > vae.log 2>&1
python $DEPLOY vae/proj/output/sd_card 5000 --out-dir vae --timeout 120 >> vae.log 2>&1
python real_qubit.py              > qubit.log 2>&1
python $DEPLOY qubit/proj/output/sd_card 5000 --out-dir qubit --timeout 120 >> qubit.log 2>&1
python real_autoencoder.py        > autoencoder.log 2>&1
python $DEPLOY autoencoder/proj/output/sd_card 5000 --out-dir autoencoder --timeout 120 >> autoencoder.log 2>&1
python real_b_tagging.py          > b_tagging.log 2>&1
python $DEPLOY b_tagging/proj/output/sd_card 5000 --out-dir b_tagging --timeout 120 >> b_tagging.log 2>&1
python real_engine_anomaly.py     > engine_anomaly.log 2>&1
python $DEPLOY engine_anomaly/proj/output/sd_card 5000 --out-dir engine_anomaly --timeout 120 >> engine_anomaly.log 2>&1
python real_gravitational_wave.py > gravitational_wave.log 2>&1
python $DEPLOY gravitational_wave/proj/output/sd_card 5000 --out-dir gravitational_wave --timeout 120 >> gravitational_wave.log 2>&1
python real_jetformer_tiny_m0.py  > jetformer_tiny_m0.log 2>&1
python $DEPLOY jetformer_tiny_m0/proj/output/sd_card 5000 --out-dir jetformer_tiny_m0 --timeout 120 >> jetformer_tiny_m0.log 2>&1
python real_jetformer_tiny_m1.py  > jetformer_tiny_m1.log 2>&1
python $DEPLOY jetformer_tiny_m1/proj/output/sd_card 5000 --out-dir jetformer_tiny_m1 --timeout 120 >> jetformer_tiny_m1.log 2>&1
python real_jetformer_tiny_m2.py  > jetformer_tiny_m2.log 2>&1
python $DEPLOY jetformer_tiny_m2/proj/output/sd_card 5000 --out-dir jetformer_tiny_m2 --timeout 120 >> jetformer_tiny_m2.log 2>&1
python real_jetformer_150p.py     > jetformer_150p.log 2>&1
python $DEPLOY jetformer_150p/proj/output/sd_card 5000 --out-dir jetformer_150p --timeout 120 >> jetformer_150p.log 2>&1
python real_jetformer_jetclass.py > jetformer_jetclass.log 2>&1
python $DEPLOY jetformer_jetclass/proj/output/sd_card 5000 --out-dir jetformer_jetclass --timeout 120 >> jetformer_jetclass.log 2>&1
