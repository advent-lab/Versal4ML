#!/bin/bash

# Function to display usage
usage() {
    echo "Usage: source env_source.sh <Server_Name>"
    echo "Server_Name : hacc, advent, advent_vek, advent_rigel"
}

# Load the Advent Sirius environment 
advent_vek_env(){
    echo "Loading advent VEK280 Vitis development enviroment"

    source /mnt/vault1/kmhatre/Software/AMD/Vitis/2024.1/settings64.sh
    export XILINX_VERSAL=/opt/AMD/common_files/xilinx-versal-common-v2024.1/
    source $XILINX_VERSAL/environment-setup-cortexa72-cortexa53-xilinx-linux

    export ROOTFS=/opt/AMD/common_files/xilinx-versal-common-v2024.1/rootfs.ext4  
    export IMAGE=/opt/AMD/common_files/xilinx-versal-common-v2024.1/Image
    export PLATFORM_REPO_PATHS=/mnt/vault1/kmhatre/Software/AMD/Vitis/2024.1/base_platforms/

    source /opt/xilinx/xrt/setup.sh
}

# Load the Rigel environment 
advent_vek_rigel_env(){
    echo "Loading advent VEK280 Vitis development enviroment"

    source /mnt/vault0/tools/Vitis_2025.2/2025.2/Vitis/settings64.sh
    export XILINX_VERSAL=/mnt/vault0/tools/Vitis_2025.2/xilinx-versal-common-v2025.2/
    source $XILINX_VERSAL/environment-setup-cortexa72-cortexa53-amd-linux

    export ROOTFS=/mnt/vault0/tools/Vitis_2025.2/xilinx-versal-common-v2025.2/rootfs.ext4
    export IMAGE=/mnt/vault0/tools/Vitis_2025.2/xilinx-versal-common-v2025.2/Image
    export PLATFORM_REPO_PATHS=/mnt/vault0/tools/Vitis_2025.2/2025.2/Vitis/base_platforms/

    source /opt/xilinx/xrt/setup.sh
}

# Load the Rigel environment 
advent_vek_rigel_2024_1_env(){
    echo "Loading advent VEK280 Vitis development enviroment"

    source /mnt/vault0/tools/Vitis_2024.1/Vitis/2024.1/settings64.sh
    export XILINX_VERSAL=/mnt/vault0/tools/Vitis_2024.1/xilinx-versal-common-v2024.1
    source $XILINX_VERSAL/environment-setup-cortexa72-cortexa53-xilinx-linux

    export ROOTFS=/mnt/vault0/tools/Vitis_2024.1/xilinx-versal-common-v2024.1/rootfs.ext4
    export IMAGE=/mnt/vault0/tools/Vitis_2024.1/xilinx-versal-common-v2024.1/Image
    export PLATFORM_REPO_PATHS=/mnt/vault0/tools/Vitis_2024.1/Vitis/2024.1/base_platforms/

    source /opt/xilinx/xrt/setup.sh
}

# Load the Advent Sirius environment 
advent_env(){
    echo "Loading Advent Vitis Enviroment"

    source /mnt/vault1/kmhatre/Software/AMD/Vitis/2022.2/settings64.sh
    export XILINX_VERSAL=/opt/AMD/common_files/xilinx-versal-common-v2022.2/
    source $XILINX_VERSAL/environment-setup-cortexa72-cortexa53-xilinx-linux

    export ROOTFS=/opt/AMD/common_files/xilinx-versal-common-v2022.2/rootfs.ext4  
    export IMAGE=/opt/AMD/common_files/xilinx-versal-common-v2022.2/Image
    export PLATFORM_REPO_PATHS=/mnt/vault1/kmhatre/Software/AMD/Vitis/2022.2/base_platforms/

}

# Load the HACC environment 
hacc_env(){
    echo "Loading HACC Vitis Enviroment"
    source /tools/Xilinx/Vitis/2022.2/settings64.sh
    source /opt/xilinx/xrt/setup.sh
}

# Print the environment
print_env(){
    echo ""
    which aiecompiler

    echo "Aiecompiler:"
    echo ""
    echo "Vivado:"
    which vivado

    echo ""
    echo "Vitis:"
    which vitis

    echo ""
    echo "Vitis HLS:"
    which vitis_hls
    echo ""
}


# Check if any input is provided
if [ -z "$1" ]; then
    echo "Error: No input provided."
    usage
fi

# Get the input string
input=$1

# Perform actions based on the input string
case $input in
    hacc)
        echo "Loading environment variables for HACC"
        hacc_env
        print_env
        ;;
    advent)
        echo "Loading environment variables for Advent - Sirius | VCK190"
        advent_env
        print_env
        ;;
    advent_vek)
        echo "Loading environment variables for Advent - Sirius | VEK280"
        advent_vek_env
        print_env
        ;;
    advent_rigel)
        echo "Loading environment variables for Advent - Rigel | VEK280"
        advent_vek_rigel_env
        print_env
        ;;
    advent_rigel_2024_1)
        echo "Loading Vitis 2024.1 | VEK280"
        advent_vek_rigel_2024_1_env
        print_env
        ;;                
    help)
        usage
        ;;
    *)
        echo "Unknown input: $input"
        echo "Try 'help'"
        ;;
esac