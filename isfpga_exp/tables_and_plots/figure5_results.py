#!/usr/bin/env python3
"""Prints the numbers behind the paper's Figure 5 (fig:scaling) from the designs figure5.sh built, one row per design:
model, size, mapping, latency and interval (us), DSPs as % of the device. A design that did not finish shows where it
stopped (the figure's crosses).

    python3 figure5_results.py            one table (Markdown)

"""
import sys

sys.dont_write_bytecode = True   # no __pycache__ next to the scripts
from results_common import design, part_designs, pct

PARAMETERS = {
    'mlp': {'5k': 4752, '10k': 9408, '25k': 24896, '50k': 49600, '100k': 98944, '250k': 263168, '500k': 525824,
            '750k': 788224, '1m': 1050624},
    'transformer': {'12k': 12704, '25k': 25408, '50k': 49984, '100k': 99968, '200k': 198272, '500k': 444864,
                    '750k': 789760, '1m': 889728},
}
MAPPINGS = {  # the figure's legend
    'mlp': {'AAAAA': 'all AIE', 'AAAAP': 'SM on PL', 'PPPPP': 'all PL'},
    'transformer': {'AAAAA': 'all AIE', 'AAPAA': 'SM on PL', 'PAPAP': 'SM + LN on PL', 'PPPPP': 'all PL'},
}
COLUMNS = ['Model', 'Size', 'Parameters', 'Mapping', 'Placement', 'Latency (us)', 'Interval (us)', 'DSP',
           'DSP (%)', 'Design', 'Status']


def rows():
    out = []
    for folder, name, _ in part_designs('figure5'):
        _, model, size, placement = name.split('_')[:4]       # scaling_<model>_<size>_<placement>[_...]
        r = design(folder, name)
        v = r['values']
        out.append([model, size, PARAMETERS[model][size], MAPPINGS[model][placement], placement,
                    f"{v['latency']:.2f}" if v else '', f"{v['interval']:.2f}" if v else '',
                    int(v['dsp']) if v else '', pct(v['dsp'], r['avail']['dsp']) if v else '', name,
                    'ok' if v else r['status']])
    return out


if __name__ == '__main__':
    results = rows()
    print('## Figure 5\n')
    print('| ' + ' | '.join(COLUMNS) + ' |')
    print('|---' * len(COLUMNS) + '|')
    for r in results:
        print('| ' + ' | '.join(f'{x:,}' if isinstance(x, int) else str(x) for x in r) + ' |')
