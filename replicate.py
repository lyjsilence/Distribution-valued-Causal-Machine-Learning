"Train the simulation estimators and report Tables 1--5 and Figure 3."

import argparse
from pathlib import Path

import numpy as np
import torch

from estimation import load_results, train
from report import export

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description="Train the simulation models or report results from your own run."
    )
    parser.add_argument("--mode", choices=("train", "report"), default="train")
    parser.add_argument(
        "--target",
        choices=("all", "table1", "table2", "table3", "table4", "table5", "figure3"),
        default="all",
        help="Select the table or figure to write after training or in report mode.",
    )
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs/simulation")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/paper")
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.mode == "train":
        train(args.cache, args.reps, args.device)
    parameters = np.loadtxt(
        ROOT / "cost_grid.csv", delimiter=",", skiprows=1, usecols=(1, 2)
    )
    data = load_results(args.cache, args.reps, parameters)
    export(data, args.output, args.target)


if __name__ == "__main__":
    main()
