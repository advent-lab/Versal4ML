# Paths and environment for the part scripts in this folder
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # the repository root, two folders up from this file
EXP=$REPO/isfpga_exp
MLP=$EXP/mlp                                # the tutorial-style scripts, one folder per kind of model
TRANSFORMER=$EXP/transformer
REAL=$EXP/real_networks
BOARD_IP=0.0.0.0                            # IP address of the VEK280 for the board runs: set it before running
DEPLOY="$REPO/scripts/hw_deploy.py --ip $BOARD_IP"   # runs a built design on the VEK280
unset LD_LIBRARY_PATH
# AMD tools: Vitis 2025.2, the Versal common image 2025.2 and XRT 2025.2 (change the paths to your install)
# source /mnt/vault2/tools/AMD/2025.2/Vitis/settings64.sh > /dev/null 2>&1
# export XILINX_VERSAL=/mnt/vault2/tools/AMD/xilinx-versal-common-v2025.2/install/
# source $XILINX_VERSAL/environment-setup-cortexa72-cortexa53-amd-linux > /dev/null 2>&1
# export ROOTFS=/mnt/vault2/tools/AMD/xilinx-versal-common-v2025.2/rootfs.ext4
# export IMAGE=/mnt/vault2/tools/AMD/xilinx-versal-common-v2025.2/Image
export PLATFORM_REPO_PATHS=/mnt/vault2/tools/AMD/2025.2/Vitis/base_platforms/
# source /mnt/vault2/tools/AMD/xrt_2025_2/opt/xilinx/xrt/setup.sh > /dev/null 2>&1
source /mnt/vault0/tools/Vitis_2025.2/2025.2/Vitis/settings64.sh
export XILINX_VERSAL=/mnt/vault0/tools/Vitis_2025.2/xilinx-versal-common-v2025.2/
source $XILINX_VERSAL/environment-setup-cortexa72-cortexa53-amd-linux
export ROOTFS=/mnt/vault0/tools/Vitis_2025.2/xilinx-versal-common-v2025.2/rootfs.ext4
export IMAGE=/mnt/vault0/tools/Vitis_2025.2/xilinx-versal-common-v2025.2/Image
export PLATFORM_REPO_PATHS=/mnt/vault0/tools/Vitis_2025.2/2025.2/Vitis/base_platforms/
# source /opt/xilinx/xrt/setup.sh

source $REPO/venv/bin/activate
