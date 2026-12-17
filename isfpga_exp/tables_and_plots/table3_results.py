#!/usr/bin/env python3
"""Prints the paper's Table 3 (tab:parallelism_transformer_nl_on_pl) from the designs table3.sh built, one row per
design. A design that did not finish shows where it stopped.

    python3 table3_results.py            the table (Markdown)

"""
import json
import os
import sys

sys.dont_write_bytecode = True   # no __pycache__ next to the scripts
from results_common import count_pct, design, gops, options, part_designs, time_us

OPS = 58_720_256
LAYERS = [  # column, node in aie_pipeline.json, command line option
    ('Q/K/V', 'enc0_attn_q_aie', '--qkv'),
    ('Proj.', 'enc0_attn_proj_aie', '--proj'),
    ('FC1', 'enc0_mlp_fc1_aie', '--fc1'),
    ('FC2', 'enc0_mlp_fc2_aie', '--fc2'),
    ('AV', 'enc0_attn_qk_aie_h0_ctx_aie', '--av'),
]


def parallelism(folder, name, line):
    path = os.path.join(folder, name, 'proj/aie_pipeline.json')
    opts = options(line)
    if not os.path.isfile(path):
        return [opts.get(opt, 'auto') for _, _, opt in LAYERS]
    par = {e['node']: e['config']['parallelism'] for e in json.load(open(path))['execution']}
    return [f"{par[node]['cas_num']}x{par[node]['cas_length']}" for _, node, _ in LAYERS]


def rows():
    out = []
    for num, (folder, name, line) in enumerate(part_designs('table3'), 1):
        opts = options(line)
        r = design(folder, name)
        r.update(num=num, par=parallelism(folder, name, line),
                 rf=[opts.get('--ln-rf', '1'), opts.get('--sm-rf', '1')])
        out.append(r)
    return out


def cells(r):
    v = r['values']
    return [count_pct(r, k) for k in ('tiles', 'lut', 'ff', 'dsp', 'bram')] + \
        [time_us(v['latency']), time_us(v['interval']), gops(OPS / v['interval'] / 1e3)]


def markdown(results):
    print('## Table 3\n')
    print('| # | ' + ' | '.join(c for c, _, _ in LAYERS) + ' | LN RF | SM RF | #AIEs | LUT | FF | DSP | BRAM | '
          'Latency (us) | Interval (us) | Throughput (GOP/s) |')
    print('|---' * 16 + '|')
    for r in results:
        res = cells(r) if r['values'] else [r['status']] + [''] * 7
        print(f"| {r['num']} | " + ' | '.join(r['par'] + r['rf'] + res) + ' |')
    print('\nAIEs per layer: cascade number x cascade length. #AIEs, LUT, FF, DSP, BRAM: count (% of the device).')


if __name__ == '__main__':
    markdown(rows())
