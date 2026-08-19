"""Print the metrics stored in .out/*_results.pt by the evaluation pipeline.

    python show_results.py            # reads <repo>/.out
    python show_results.py --dir path # reads another result directory
"""

import argparse
from pathlib import Path

import torch

DEFAULT_RESULT_DIR = Path(__file__).resolve().parent / '.out'


def format_panoptic(value):
    """Render a PanopticQuality result, which is per-class (rows) x (PQ, SQ, RQ) or a scalar."""
    if value is None:
        return "n/a"
    tensor = torch.as_tensor(value)
    if tensor.ndim == 2:
        rows = {0: "cells", 1: "background"}
        return " | ".join(
            f"{rows.get(i, i)}: PQ={row[0]:.4f} SQ={row[1]:.4f} RQ={row[2]:.4f}"
            for i, row in enumerate(tensor.tolist())
        )
    if tensor.ndim == 1:
        return f"PQ={tensor[0]:.4f} SQ={tensor[1]:.4f} RQ={tensor[2]:.4f}"
    return f"{tensor.item():.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dir', type=Path, default=DEFAULT_RESULT_DIR,
                        help=f'directory holding *_results.pt (default: {DEFAULT_RESULT_DIR})')
    args = parser.parse_args()

    paths = sorted(args.dir.glob("*_results.pt"))
    if not paths:
        raise SystemExit(f"No *_results.pt found in {args.dir}")

    for path in paths:
        results = torch.load(path, map_location='cpu')
        print("=" * 100)
        print(path.stem)

        # "OP" is the key an earlier revision used for PanopticQuality; it is *not* MPQ.
        panoptic = results.get("PO", results.get("OP"))
        if "PO" not in results and "OP" in results:
            print("  note: legacy result file (key 'OP'); produced before the current metric setup")

        ap = results.get("AP")
        if ap is None:
            print(f"  AP  : n/a ({results.get('AP_unavailable_reason', 'not recorded')})")
        elif float(ap['map']) < 0:
            # -1 is torchmetrics' "never updated" sentinel: the model returns no confidences.
            print("  AP  : n/a (model returns no per-instance confidence scores)")
        else:
            print(f"  AP  : map={float(ap['map']):.4f} map_50={float(ap['map_50']):.4f} "
                  f"map_75={float(ap['map_75']):.4f}")

        print(f"  PQ  : {format_panoptic(panoptic)}")
        print(f"  MPQ : {format_panoptic(results.get('MPO'))}")

        mean_ns = results.get("Inf_time_avg")
        median_ns = results.get("Inf_time_median")
        if mean_ns is not None:
            line = f"  time: mean {mean_ns / 1e6:.1f} ms"
            if median_ns is not None:
                line += f", median {median_ns / 1e6:.1f} ms"
            if results.get("frames"):
                line += f" over {results['frames']} frames"
            print(line)
    print("=" * 100)


if __name__ == '__main__':
    main()
