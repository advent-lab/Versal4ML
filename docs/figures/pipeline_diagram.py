import argparse
import matplotlib.pyplot as plt

# Lanes (top -> bottom on the plot): (label, color, duration_us)
# Layout is controlled by the --overlap / --no-overlap CLI flag:
#   --overlap    : every stage starts at t=0 (complete overlap, max parallelism)
#   --no-overlap : stages run back-to-back (sequential)
lanes = [
    ("PL - MT",      "#90C8E8", 3.71),
    ("MT - AIE Mem", "#F5C77E", 3.26),
    ("AIE compute",  "#E89A9A", 4.46),
    ("AIE Mem - MT", "#B89AD9", 3.3),
    ("MT - PL",      "#9AD9A8", 3.3),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Render the AIE pipeline diagram.")
    overlap_grp = parser.add_mutually_exclusive_group()
    overlap_grp.add_argument(
        '--overlap', dest='overlap', action='store_true',
        help='Use per-stage overlap values (default).',
    )
    overlap_grp.add_argument(
        '--no-overlap', dest='overlap', action='store_false',
        help='Force every stage to run sequentially (overlap = 0).',
    )
    parser.set_defaults(overlap=True)
    parser.add_argument(
        '-o', '--output', default='pipeline_diagram.png',
        help='Output image path (default: pipeline_diagram.png).',
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve start times from durations.
    # --overlap     : every stage starts at t=0 (complete overlap).
    # --no-overlap  : each stage starts when the previous one ends (sequential).
    starts = []
    prev_end = 0.0
    for i, (_name, _color, dur) in enumerate(lanes):
        start = 0.0 if (i == 0 or args.overlap) else prev_end
        starts.append(start)
        prev_end = start + dur

    total_time = max(s + lanes[i][2] for i, s in enumerate(starts))

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, ((name, color, dur), start) in enumerate(zip(lanes, starts)):
        y = len(lanes) - 1 - i  # first entry sits at the top
        ax.axhspan(y - 0.5, y + 0.5, facecolor=color, alpha=0.2)
        ax.broken_barh([(start, dur)], (y - 0.4, 0.8),
                       facecolors=color, edgecolor='gray')
        ax.text(start + dur / 2, y, f"{name}\n{dur} μs", ha='center', va='center', fontsize=12)

    ax.set_xlabel("Time (μs)", fontsize=14)
    ax.set_ylabel("Pipeline stage", fontsize=14)
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels([name for name, *_ in reversed(lanes)], fontsize=12)
    ax.tick_params(axis='both', labelsize=12)
    ax.set_xlim(0, total_time * 1.05)
    ax.set_ylim(-0.5, len(lanes) - 0.5)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(args.output, dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    main()
