#!/usr/bin/env python3
"""Prints the paper's Table 2 (tab:partition_sweep) from the designs table2.sh built. A design that did not finish shows
where it stopped.

    python3 table2_results.py            the table (Markdown)
"""
import os
import sys

sys.dont_write_bytecode = True   # no __pycache__ next to the scripts
from results_common import count_pct, design, gops, part_designs, time_us

MLP_OPS = 2 * 256 * 4 * 256 * 256               # batch 256 x 4 Dense layers 256 -> 256 = 134,217,728
T, E, H, F = 128, 128, 2, 512                   # tokens, embedding, heads, MLP hidden width
TRANSFORMER_OPS = 2 * (T * (3 * E * E + E * E + E * F + F * E)   # Q, K, V, output projection, MLP fc1, fc2
                       + 2 * H * T * T * (E // H))               # QK^T and AV, per head = 58,720,256

MODELS = {  # the design's folder: label in the table, operations per inference
    'mlp': ('MLP 263K, batch 256', MLP_OPS),
    'transformer': ('Transformer 198K', TRANSFORMER_OPS),
}


def rows():
    out = []
    for num, (folder, name, line) in enumerate(part_designs('table2'), 1):
        r = design(folder, name)
        r.update(num=num, model=os.path.basename(folder), config=line.split()[2])
        out.append(r)
    return out


def cells(r):
    v = r['values']
    return [count_pct(r, k) for k in ('tiles', 'lut', 'ff', 'dsp', 'bram')] + \
        [time_us(v['latency']), time_us(v['interval']), gops(MODELS[r['model']][1] / v['interval'] / 1e3)]


def markdown(results):
    print('## Table 2\n')
    print('| # | Config | AIE tiles | LUT | FF | DSP | BRAM | Latency (us) | Interval (us) | Throughput (GOP/s) |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    model = None
    for r in results:
        if r['model'] != model:
            model = r['model']
            print(f'| | *{MODELS[model][0]}* | | | | | | | | |')
        row = cells(r) if r['values'] else [r['status']] + [''] * 7
        print(f"| {r['num']} | {r['config']} | " + ' | '.join(row) + ' |')
    print('\nAIE tiles, LUT, FF, DSP, BRAM: count (% of the device).')


if __name__ == '__main__':
    markdown(rows())
