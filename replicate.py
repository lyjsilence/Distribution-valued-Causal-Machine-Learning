"Reproduce simulation Tables 1--5 and Figure 3."

import argparse
from pathlib import Path

import torch

from data import generate
from estimation import cost_grid, load_results, run
from report import export

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("generate", "run", "aggregate"), default="run")
    parser.add_argument(
        "--target",
        choices=("all", "table1", "table2", "table3", "table4", "table5", "figure3"),
        default="all",
        help="Select the output in aggregate mode.",
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs/simulation")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/paper")
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.mode == "generate":
        generate(args.data_dir, args.reps)
    elif args.mode == "run":
        run(args.data_dir, args.cache, args.reps, args.device)
    else:
        data = load_results(args.cache, args.reps, cost_grid())
        export(data, args.output, args.target)


if __name__ == "__main__":
    main()
