"""Statistical correlation between the bins of each unfolded observable, from the bootstrap replicas."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

import utils
from plot_from_batches import (
    accumulate_bootstrap_histograms,
    centauro_var_names,
    get_batch_files,
    to_density,
    var_names,
)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_folder", required=True, help="Folder with batch files")
    parser.add_argument("--plot_folder", default="../plots")
    parser.add_argument(
        "--prefix", default="H1_Oct2026", help="Start of the file names"
    )
    parser.add_argument("--period", default="Eplus0607")
    parser.add_argument("--batch_tag", default="iter4_step2")
    parser.add_argument("--niter", type=int, default=4)
    parser.add_argument(
        "--nboot",
        type=int,
        default=26,
        help="Same as in plot_from_batches.py: uses weights1 to weights(nboot - 1)",
    )
    return parser.parse_args()


def plot_correlation(info, correlation, n_replicas):
    n_bins = len(correlation)
    fig, ax = plt.subplots(figsize=(11, 12.5))
    fig.subplots_adjust(left=0.14, right=0.88, bottom=0.06, top=0.76)
    image = ax.imshow(correlation, vmin=-1, vmax=1, origin="lower", cmap="RdBu_r")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label("Correlation")

    # One cell per bin, with the bin edges as tick labels
    edges = np.arange(n_bins + 1) - 0.5
    labels = [f"{float(f'{edge:.2g}'):g}" for edge in info.binning]
    ax.set_xticks(edges, labels)
    ax.set_yticks(edges, labels)
    ax.minorticks_off()
    ax.tick_params(pad=10)

    utils.FormatFig(info.name, info.name, ax, xpos=0.8, ypos=1.34)
    ax.text(
        0,
        1.34,
        f"Statistical correlation\n{n_replicas} bootstraps",
        transform=ax.transAxes,
        va="top",
        fontsize=22,
    )
    return fig


def main():
    flags = parse_arguments()
    files = get_batch_files(
        flags.data_folder,
        flags.period,
        flags.batch_tag,
        suffix="boot",
        use_sys=False,
        bootstrap=True,
    )["Rapgap"]
    if not files:
        raise FileNotFoundError(f"No bootstrap batch files in {flags.data_folder}")
    iter_step = f"_iter{flags.niter}_step2"
    os.makedirs(flags.plot_folder, exist_ok=True)

    for var in var_names + centauro_var_names:
        info = utils.ObservableInfo(var)
        counts = accumulate_bootstrap_histograms(
            files, var, info.binning, flags.nboot, iter_step
        )
        counts = counts[np.any(counts > 0, axis=1)]
        if len(counts) < 2:
            raise ValueError(f"Found {len(counts)} bootstraps for {iter_step}")
        densities = np.array([to_density(c, info.binning) for c in counts])

        # Covariance of the bins over the replicas, divided by their standard deviations
        correlation = np.corrcoef(densities, rowvar=False)

        fig = plot_correlation(info, correlation, len(counts))
        name = f"{flags.prefix}_{flags.period}_{var}_stat_correlation{iter_step}.pdf"
        fig.savefig(os.path.join(flags.plot_folder, name))
        plt.close(fig)
        print(f"{var}: {len(counts)} bootstraps, {name}")


if __name__ == "__main__":
    main()
