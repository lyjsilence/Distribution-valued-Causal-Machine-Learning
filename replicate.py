"Command-line entry point and small saved-model checks."

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import DOSES, folds, inputs
from report import export, export_sensitivity
from training import cnf_density, load_cnf, load_nfr, nfr_coefficients

ROOT = Path(__file__).resolve().parent


def check(cache, device="cpu"):
    """Verify first/last saved replications and small batches of their nuisance predictions."""
    torch.set_num_threads(1)
    cache = Path(cache)
    with np.load(ROOT / "reference/results.npz") as archive:
        expected = dict(archive)
    replications = sorted((int(path.stem[1:]) for path in cache.glob("r*.npz")))
    if not replications:
        raise FileNotFoundError(f"No saved replications in {cache}")
    for replication in sorted({replications[0], replications[-1]}):
        with np.load(cache / f"r{replication:03d}.npz") as saved:
            for key in ("outcome_loss", "gps_loss", "grid_loss", "policy_estimates"):
                np.testing.assert_allclose(
                    saved[key], expected[key][replication], rtol=0, atol=1e-12
                )
        sample_data = inputs(replication)
        for fold, (_, heldout) in enumerate(folds(replication)):
            rows = sample_data[heldout[:32]]
            for case in ("original", "dispersion", "upper_tail", "lower_tail"):
                saved = torch.load(
                    cache / case / f"nfr_r{replication:03d}_f{fold}.pt",
                    map_location="cpu",
                )
                model = load_nfr(saved, device)
                for dose in DOSES:
                    raw = rows.copy()
                    raw[:, -1] = dose
                    coefficients = nfr_coefficients(saved, model, raw, device)
                    assert np.isfinite(coefficients).all()
                    assert np.min(np.diff(coefficients, axis=1)) >= -1e-08
            saved = torch.load(
                cache / "gps" / f"cnf_r{replication:03d}_f{fold}.pt", map_location="cpu"
            )
            assert saved["training_rule"] == "validation_checkpoint"
            model = load_cnf(saved, device)
            with np.load(
                cache / "gps" / f"density_r{replication:03d}_f{fold}.npz"
            ) as densities:
                expected_density = densities["density"][4, :, :32]
            for dose_index, dose in enumerate(DOSES):
                raw = rows.copy()
                raw[:, -1] = dose
                np.testing.assert_allclose(
                    cnf_density(saved, model, raw, device),
                    expected_density[dose_index],
                    rtol=0,
                    atol=3e-05,
                )
        print(f"Checked saved replication {replication}")


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the manuscript simulations."
    )
    parser.add_argument(
        "--mode",
        choices=("archive", "train", "sensitivity", "check"),
        default="archive",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/paper")
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "outputs/models/cnf_checkpoint"
    )
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    reference = ROOT / "reference"
    with np.load(reference / "results.npz") as saved:
        data = dict(saved)
    if args.mode == "train":
        from estimation import train

        with np.load(reference / "grid_truth.npz") as saved:
            grid_truth = dict(saved)
        data = train(data, grid_truth, args.cache, args.reps, args.device)
    elif args.mode == "sensitivity":
        from estimation import train_sensitivity

        size_results, bandwidth_results = train_sensitivity(
            args.cache, args.reps, device=args.device
        )
        export_sensitivity(size_results, bandwidth_results, args.output)
        return
    elif args.mode == "check":
        check(args.cache, args.device)
    export(data, args.output)
    size_results = pd.read_csv(reference / "Figure7_replications.csv")
    bandwidth_results = pd.read_csv(reference / "Figure8_replications.csv")
    export_sensitivity(size_results, bandwidth_results, args.output)


if __name__ == "__main__":
    main()
