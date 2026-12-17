#!/usr/bin/env python3
"""Prints the numbers behind the paper's Figure 6 (fig:io_kernels_overhead) from the designs figure6.sh built, one row
per design: AIEs per layer, AIE-PL crossings, PLIOs, latency and interval. A design that did not finish shows where it
stopped.

    python3 figure6_results.py            one table (Markdown)

"""
import re
import sys

sys.dont_write_bytecode = True   # no __pycache__ next to the scripts
from results_common import design, part_designs

COLUMNS = ['AIEs per layer', 'Crossings', 'PLIOs', 'Latency (us)', 'Interval (us)', 'Design', 'Status']


def rows():
    out = []
    for folder, name, _ in part_designs('figure6'):
        cores, crossings = map(int, re.search(r'_c(\d+)_x(\d+)$', name).groups())
        r = design(folder, name)
        v = r['values']
        out.append([cores, crossings, v['plios'] if v else '', f"{v['latency']:.2f}" if v else '',
                    f"{v['interval']:.2f}" if v else '', name, 'ok' if v else r['status']])
    return out


if __name__ == '__main__':
    results = rows()
    print('## Figure 6\n')
    print('| ' + ' | '.join(COLUMNS) + ' |')
    print('|---' * len(COLUMNS) + '|')
    for r in results:
        print('| ' + ' | '.join(str(x) for x in r) + ' |')
