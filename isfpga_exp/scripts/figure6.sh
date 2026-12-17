#!/bin/bash
# Paper Figure 6 (AIE-PL crossings on a 20-layer MLP with 10 of its 20 layers on the PL; 1 and 4 AIEs per layer):
# 20 designs, not built yet (the paper's earlier layouts took about 15 hours).
# Run alone or through isfpga_exp/run.sh:
#   ./isfpga_exp/scripts/figure6.sh > isfpga_exp/scripts/figure6.out 2>&1
# Each design is a build line and a board line ($DEPLOY) that appends to the same log
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

cd $MLP || exit 1
python crossing_mlp.py 1 1     > crossing_mlp_half_c1_x01.log 2>&1
python $DEPLOY crossing_mlp_half_c1_x01/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c1_x01 --timeout 120 >> crossing_mlp_half_c1_x01.log 2>&1
python crossing_mlp.py 1 2     > crossing_mlp_half_c1_x02.log 2>&1
python $DEPLOY crossing_mlp_half_c1_x02/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c1_x02 --timeout 120 >> crossing_mlp_half_c1_x02.log 2>&1
python crossing_mlp.py 1 4     > crossing_mlp_half_c1_x04.log 2>&1
python $DEPLOY crossing_mlp_half_c1_x04/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c1_x04 --timeout 120 >> crossing_mlp_half_c1_x04.log 2>&1
python crossing_mlp.py 1 6     > crossing_mlp_half_c1_x06.log 2>&1
python $DEPLOY crossing_mlp_half_c1_x06/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c1_x06 --timeout 120 >> crossing_mlp_half_c1_x06.log 2>&1
python crossing_mlp.py 1 8     > crossing_mlp_half_c1_x08.log 2>&1
python $DEPLOY crossing_mlp_half_c1_x08/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c1_x08 --timeout 120 >> crossing_mlp_half_c1_x08.log 2>&1
python crossing_mlp.py 1 10    > crossing_mlp_half_c1_x10.log 2>&1
python $DEPLOY crossing_mlp_half_c1_x10/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c1_x10 --timeout 120 >> crossing_mlp_half_c1_x10.log 2>&1
python crossing_mlp.py 1 12    > crossing_mlp_half_c1_x12.log 2>&1
python $DEPLOY crossing_mlp_half_c1_x12/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c1_x12 --timeout 120 >> crossing_mlp_half_c1_x12.log 2>&1
python crossing_mlp.py 1 14    > crossing_mlp_half_c1_x14.log 2>&1
python $DEPLOY crossing_mlp_half_c1_x14/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c1_x14 --timeout 120 >> crossing_mlp_half_c1_x14.log 2>&1
python crossing_mlp.py 1 16    > crossing_mlp_half_c1_x16.log 2>&1
python $DEPLOY crossing_mlp_half_c1_x16/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c1_x16 --timeout 120 >> crossing_mlp_half_c1_x16.log 2>&1
python crossing_mlp.py 1 18    > crossing_mlp_half_c1_x18.log 2>&1
python $DEPLOY crossing_mlp_half_c1_x18/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c1_x18 --timeout 120 >> crossing_mlp_half_c1_x18.log 2>&1
python crossing_mlp.py 4 1     > crossing_mlp_half_c4_x01.log 2>&1
python $DEPLOY crossing_mlp_half_c4_x01/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c4_x01 --timeout 120 >> crossing_mlp_half_c4_x01.log 2>&1
python crossing_mlp.py 4 2     > crossing_mlp_half_c4_x02.log 2>&1
python $DEPLOY crossing_mlp_half_c4_x02/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c4_x02 --timeout 120 >> crossing_mlp_half_c4_x02.log 2>&1
python crossing_mlp.py 4 4     > crossing_mlp_half_c4_x04.log 2>&1
python $DEPLOY crossing_mlp_half_c4_x04/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c4_x04 --timeout 120 >> crossing_mlp_half_c4_x04.log 2>&1
python crossing_mlp.py 4 6     > crossing_mlp_half_c4_x06.log 2>&1
python $DEPLOY crossing_mlp_half_c4_x06/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c4_x06 --timeout 120 >> crossing_mlp_half_c4_x06.log 2>&1
python crossing_mlp.py 4 8     > crossing_mlp_half_c4_x08.log 2>&1
python $DEPLOY crossing_mlp_half_c4_x08/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c4_x08 --timeout 120 >> crossing_mlp_half_c4_x08.log 2>&1
python crossing_mlp.py 4 10    > crossing_mlp_half_c4_x10.log 2>&1
python $DEPLOY crossing_mlp_half_c4_x10/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c4_x10 --timeout 120 >> crossing_mlp_half_c4_x10.log 2>&1
python crossing_mlp.py 4 12    > crossing_mlp_half_c4_x12.log 2>&1
python $DEPLOY crossing_mlp_half_c4_x12/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c4_x12 --timeout 120 >> crossing_mlp_half_c4_x12.log 2>&1
python crossing_mlp.py 4 14    > crossing_mlp_half_c4_x14.log 2>&1
python $DEPLOY crossing_mlp_half_c4_x14/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c4_x14 --timeout 120 >> crossing_mlp_half_c4_x14.log 2>&1
python crossing_mlp.py 4 16    > crossing_mlp_half_c4_x16.log 2>&1
python $DEPLOY crossing_mlp_half_c4_x16/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c4_x16 --timeout 120 >> crossing_mlp_half_c4_x16.log 2>&1
python crossing_mlp.py 4 18    > crossing_mlp_half_c4_x18.log 2>&1
python $DEPLOY crossing_mlp_half_c4_x18/proj/output/sd_card 5000 --out-dir crossing_mlp_half_c4_x18 --timeout 120 >> crossing_mlp_half_c4_x18.log 2>&1
