"""Shared by the <part>_results.py scripts: finds a part's designs, reads one design's numbers from its reports and
formats them as the paper does:

  AIE tiles    AIE cores that run a kernel: the different CR(x,y) in the "Block Mapping Report" of
               proj/Work/reports/app_mapping_analysis_report.txt (0 without an AIE graph); % of "AI ML Engines" (304).
  PLIOs        the PLIO blocks (IO(x)) in the same Block Mapping Report: model input/output streams and every AIE-PL
               crossing stream.
  LUT, FF,     the whole design after routing: proj/_x/reports/link/imp/impl_1_full_util_routed.rpt, rows "CLB LUTs",
  DSP, BRAM    "CLB Registers", "DSP Slices" and "Block RAM Tile" (a RAMB18 counts 0.5); % = Used / Available.
  Latency      "round trip" (PL - AIE - PL, one inference) in the newest hwrun_<time>.log, in us.
  Interval     "us/iter" in the same log: time per inference when inferences run back to back, in us.
"""
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)                     # isfpga_exp/
FOLDERS = {'MLP': 'mlp', 'TRANSFORMER': 'transformer', 'REAL': 'real_networks'}   # the variables of common.sh
UTIL_ROWS = {'lut': 'CLB LUTs', 'ff': 'CLB Registers', 'dsp': 'DSP Slices', 'bram': 'Block RAM Tile',
             'aie': 'AI ML Engines'}


def read(path):
    with open(path, errors='replace') as f:
        return f.read()


def part_designs(part):
    """The designs of scripts/<part>.sh in order: [(folder, name, command line)]. name is the log file's
    name without .log, which every script also gives its result folder."""
    out, folder = [], None
    for line in read(os.path.join(EXP, 'scripts', part + '.sh')).splitlines():
        m = re.match(r'cd \$(\w+)', line)
        if m:
            folder = os.path.join(EXP, FOLDERS[m.group(1)])
        elif line.startswith('python ') and not line.startswith('python $DEPLOY'):   # $DEPLOY: the board run
            out.append((folder, re.search(r'>\s*(\S+)\.log', line).group(1), line.split('#')[0].strip()))
    return out


def options(line):
    """{'--qkv': '4x1', ...} from a command line."""
    return dict(re.findall(r'(--[\w-]+)\s+(\S+)', line))


def block_mapping(path):
    """The lines of the Block Mapping Report section."""
    lines = read(path).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('Block Mapping Report:'))
    out = []
    for line in lines[start + 2:]:
        if line.startswith('===='):
            break
        out.append(line)
    return out


def aie_cores_and_plios(path):
    """(AIE cores with a kernel, PLIO blocks); (0, 0) when the design has no AIE graph."""
    if not os.path.isfile(path):
        return 0, 0
    lines = block_mapping(path)
    cores = set(c for line in lines for c in re.findall(r'CR\(\d+,\d+\)', line))
    plios = [line for line in lines if line.split()[:1] and 'PLIO' in line.split()[0] and 'IO(' in line]
    return len(cores), len(plios)


def utilization(path):
    """{key: (used, available)} for the rows in UTIL_ROWS (first occurrence of each)."""
    text = read(path)
    out = {}
    for key, name in UTIL_ROWS.items():
        # | Site Type | Used | Fixed | Prohibited | Available | Util% |
        cols = r'\s*\|\s*([\d.]+)\s*\|\s*[\d.]*\s*\|\s*[\d.]*\s*\|\s*([\d.]+)\s*\|'
        m = re.search(r'^\|\s*' + re.escape(name) + cols, text, re.M)
        out[key] = (float(m.group(1)), float(m.group(2)))
    return out


def board_run(path):
    """(exit code, latency us, interval us) from a hwrun_<time>.log."""
    text = read(path)
    rc = re.search(r'HWRUN_RC=(\d+)', text)
    lat = re.search(r'PL - AIE - PL\s*:\s*\d+\s+([\d.]+)\s+round trip', text)
    ii = re.search(r'Performance PL side \(\d+ iter\).*?Total\s*:\s*\d+\s+[\d.]+\s+([\d.]+)', text, re.S)
    return (int(rc.group(1)) if rc else None, float(lat.group(1)) if lat else None,
            float(ii.group(1)) if ii else None)


def failure(log):
    """(stage, last line) when the script's log ends in a Python traceback, else None."""
    if not os.path.isfile(log):
        return None
    text = read(log)
    if 'Traceback (most recent call last)' not in text:
        return None
    tb = text[text.rindex('Traceback (most recent call last)'):]
    last = [line for line in tb.splitlines() if line.strip()][-1].strip()
    if 'in write' in tb:
        stage = 'code generation'
    elif 'hw_deploy' in tb or 'subprocess.run' in tb:
        stage = 'board run'
    elif 'build()' in tb:
        stage = 'build (make all)'
    else:
        stage = 'script'
    return stage, last


def design(folder, name):
    """One design's numbers: {'values': {...} or None, 'avail': {...}, 'status': text when there are no numbers}."""
    d = os.path.join(folder, name)
    r = {'values': None, 'status': None}
    if not os.path.isdir(d):
        r['status'] = 'not run'
        return r
    hwruns = sorted(glob.glob(os.path.join(d, 'hwrun_*.log')))
    if not hwruns:
        fail = failure(os.path.join(folder, name + '.log'))
        r['status'] = f'stopped in {fail[0]}: {fail[1]}' if fail else 'not finished (no hwrun_*.log yet)'
        return r
    rc, lat, ii = board_run(hwruns[-1])
    if rc != 0 or lat is None or ii is None:
        r['status'] = f'board run failed (HWRUN_RC={rc})'
        return r
    u = utilization(os.path.join(d, 'proj/_x/reports/link/imp/impl_1_full_util_routed.rpt'))
    tiles, plios = aie_cores_and_plios(os.path.join(d, 'proj/Work/reports/app_mapping_analysis_report.txt'))
    r['values'] = {'tiles': tiles, 'plios': plios, 'lut': u['lut'][0], 'ff': u['ff'][0], 'dsp': u['dsp'][0],
                   'bram': u['bram'][0], 'latency': lat, 'interval': ii}
    r['avail'] = {'tiles': u['aie'][1], 'lut': u['lut'][1], 'ff': u['ff'][1], 'dsp': u['dsp'][1],
                  'bram': u['bram'][1]}
    return r


# ---- formatting, as in the paper ----
def count(x):
    return f'{x:,.1f}' if x != int(x) else f'{int(x):,}'


def pct(used, avail):
    p = 100.0 * used / avail
    if used > 0 and int(p + 0.5) == 0:
        return '<1'
    return str(int(p + 0.5))


def count_pct(r, key):
    return f"{count(r['values'][key])} ({pct(r['values'][key], r['avail'][key])})"


def time_us(x):
    return f'{x:,.1f}' if x >= 100 else f'{x:.2f}'


def gops(x):
    return f'{x:,.0f}' if x >= 1000 else f'{x:.1f}'
