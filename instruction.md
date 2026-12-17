# Versal4ML paper experiments

These scripts rebuild every design behind Tables 2-4 and Figures 5-6 of the paper, run each one on a VEK280 board,
and print the tables.

## Requirements

- A Linux host. We tested on Ubuntu 22.04
- AMD Vitis 2025.2 with an AIE license, 
- Versal common image 2025.2, 
- XRT 2025.2
- Platform `xilinx_vek280_base_202520_1`
- Python 3.10
- `tmux` on the host (every board run uses it)
- A VEK280 board with petalinux 2025.2 that mounts the SD card's boot partition at `/run/media/mmcblk0p1`

## Setup (once)

1. Install the Python environment in the repository root:

   ```bash
   python3.10 -m venv venv && source venv/bin/activate
   pip install -e . && pip install -r requirements.txt
   ```

2. Source the env and source Vitis. Every script does this through `isfpga_exp/scripts/common.sh`: put your install
   folders in its lines 11-17. It runs these commands:

   ```bash
   unset LD_LIBRARY_PATH
   source <VITIS>/settings64.sh
   export XILINX_VERSAL=<COMMON>/install/
   source $XILINX_VERSAL/environment-setup-cortexa72-cortexa53-amd-linux
   export ROOTFS=<COMMON>/rootfs.ext4
   export IMAGE=<COMMON>/Image
   export PLATFORM_REPO_PATHS=<VITIS>/base_platforms/
   source <XRT>/setup.sh
   source venv/bin/activate
   ```

   - `<VITIS>`: Vitis 2025.2, the folder with `settings64.sh` and `base_platforms/xilinx_vek280_base_202520_1`
   - `<COMMON>`: Versal common image 2025.2, the folder with `rootfs.ext4` and `Image`; install its SDK into
     `<COMMON>/install` with `<COMMON>/sdk.sh -y -d <COMMON>/install`
   - `<XRT>`: XRT 2025.2, the folder with `setup.sh` (usually `/opt/xilinx/xrt`)

   Check it: `source isfpga_exp/scripts/common.sh && which v++ aiecompiler` prints both tools.

3. Build a design and prepare the SD card:
   1. Build one design:

      ```bash
      source isfpga_exp/scripts/common.sh && cd isfpga_exp/real_networks && python real_jsc_m.py > jsc_m.log 2>&1
      ```
   2. Write `jsc_m/proj/output/sd_card.img` to the SD card
   3. Boot the board from it.

   After this, every board run copies its design to the card and reboots the board.

3. Give the board's address: edit `BOARD_IP` in `isfpga_exp/scripts/common.sh` (it has as `0.0.0.0`, a
   placeholder). The board needs a fixed IP address, and `ssh root@<board-ip>` must work from the host without a
   password.

## Running the experiments 

Run everything using `run.sh` to generate all results. 

```bash
./isfpga_exp/run.sh > isfpga_exp/run.out 2>&1
```

Or run one part at a time:

| Part | Paper | Designs | Time |
|---|---|---|---|
| `./isfpga_exp/scripts/table2.sh` | Table 2 | 10 | ~7 h |
| `./isfpga_exp/scripts/table3.sh` | Table 3 | 12 | ~9 h |
| `./isfpga_exp/scripts/table4.sh` | Table 4 | 12 | ~9 h |
| `./isfpga_exp/scripts/figure5.sh` | Figure 5 | 54 | ~38 h |
| `./isfpga_exp/scripts/figure6.sh` | Figure 6 | 20 | ~15 h |

How a run works:
- Each design is built by one line, then run on the board by the next line.
- Logs: `isfpga_exp/<mlp|transformer|real_networks>/<name>.log`.
- Board results: `<name>/hwrun_<time>.log` in the same folder.

## Script to extract results from the generated code and board runs

```bash
cd isfpga_exp/tables_and_plots
python3 table2_results.py      # add --latex for the rows in the paper's format
python3 table3_results.py
python3 table4_results.py
python3 figure5_results.py     # add --csv for plotting
python3 figure6_results.py
```