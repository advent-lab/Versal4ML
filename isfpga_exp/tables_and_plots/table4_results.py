#!/usr/bin/env python3
"""Prints the paper's Table 4 (tab:real_world_networks) from the designs table4.sh built, one row per design (model
names and partitions as in the paper: NETWORKS). A design that did not finish shows where it stopped.
    
    python3 table4_results.py            the table (Markdown)

"""
import sys

sys.dont_write_bytecode = True   # no __pycache__ next to the scripts
from results_common import design, part_designs

NETWORKS = [  # model, partition: as in the paper, in the order of table4.sh
    ('JSC-M (MLP)', 'all AIE'),
    ('VAE', 'all AIE'),
    ('Qubit readout', 'all AIE'),
    ('Autoencoder', 'all AIE'),
    ('B-tagging', 'SM on PL'),
    ('Engine anomaly', 'SM on PL'),
    ('Gravitational wave', 'SM + LN on PL'),
    ('JetFormer-tiny M0', 'SM on PL'),
    ('JetFormer-tiny M1', 'SM on PL'),
    ('JetFormer-tiny M2', 'SM on PL'),
    ('JetFormer-150P', 'SM on PL'),
    ('JetFormer-JetClass', 'SM on PL'),
]


def rows():
    designs = part_designs('table4')
    assert len(designs) == len(NETWORKS), 'table4.sh and NETWORKS differ in length'
    out = []
    for num, ((folder, name, _), (model, partition)) in enumerate(zip(designs, NETWORKS), 1):
        r = design(folder, name)
        r.update(num=num, model=model, partition=partition, name=name)
        out.append(r)
    return out


def cells(r):
    v = r['values']
    return [f"{int(v[k]):,}" for k in ('tiles', 'lut', 'ff', 'dsp')] + \
        [f"{v['latency']:.2f}", f"{v['interval']:.2f}"]


def markdown(results):
    print('## Table 4\n')
    print('| Model | Partition | #AIE | LUT | FF | DSP | Latency (us) | Interval (us) |')
    print('|---|---|---|---|---|---|---|---|')
    for r in results:
        res = cells(r) if r['values'] else [r['status']] + [''] * 5
        print(f"| {r['model']} | {r['partition']} | " + ' | '.join(res) + ' |')


if __name__ == '__main__':
    markdown(rows())
