import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from matplotlib.patches import Patch
import matplotlib.ticker as mtick
import uproot
import os
import json
import yaml
import options
import tensorflow as tf
import re
import horovod.tensorflow as hvd
import gc

# General utilities file

line_style = {
    "Baseline": "dotted",
    "Pre-trained": "-",
    "data": "dotted",
    "Rapgap reco": "-",
    "Rapgap gen": "-",
}

colors = {
    "Baseline": "black",
    "Pre-trained": "black",
    "data": "black",
    "Rapgap reco": "#7570b3",
    "Rapgap gen": "darkorange",
    "RAPGAP Binned QED": "darkorange",
}


event_names = {
    "0": r"$log(Q^2)$",
    "1": "y",
    "2": r"$e_{pT}$/Q",
    "3": r"$e_{\eta}$",
    "4": r"$e_{\phi}$",
}

jet_names = {
    "0": r"Jet $p_{T}$ [GeV]",
    "1": r"Jet $\eta$",
    "2": r"Jet $\phi$",
    "3": r"Jet E [GeV]",
    "4": r"$\mathrm{ln}(\lambda_1^1)$",
    "5": r"$\mathrm{ln}(\lambda_{1.5}^1)$",
    "6": r"$\mathrm{ln}(\lambda_{2.0}^1)$",
    "7": r"$p_\mathrm{T}\mathrm{D}$ $(\sqrt{\lambda_0^2})$",
}


particle_names = {
    "0": r"$\eta_p - \eta_e$",
    "1": r"$\phi_p - \phi_e - \pi$",
    "2": r"$log(p_{T})$",
    "3": r"$log(p_{T}/Q)$",
    "4": "log(E/Q)",
    "5": "log(E)",
    "6": r"$\sqrt{(\eta_p - \eta_e)^2 + (\phi_p - \phi_e)^2}$",
    "7": "Absolute Charge",
}


observable_names = {
    "jet_pt": r"$p_{T}^{jet}$ [GeV]",
    "jet_breit_pt": r"$p_{T}^{jet}$ [GeV] Breit frame",
    "deltaphi": r"$\Delta\phi^{jet}$ [rad]",
    "jet_tau10": r"$\mathrm{ln}(\lambda_1^1)$",
    "zjet": r"$z^{jet}$",
    "zjet_breit": r"$z^{jet}$ Breit frame",
    "zjet_centauro": r"$z^{jet} Centauro$",
    "Delta_zjet": r"$\Delta z^{jet}$",
    "jet_centauro_pt": r"$p_{T}^{jet}$ Centauro [GeV]",
}

dedicated_binning = {
    "jet_pt": np.logspace(np.log10(10), np.log10(100), 7),
    "jet_breit_pt": np.logspace(np.log10(10), np.log10(50), 7),
    "deltaphi": np.linspace(0, 1, 8),
    "jet_tau10": np.array(
        [-4.00, -3.15, -2.59, -2.18, -1.86, -1.58, -1.29, -1.05, -0.81, -0.61, 0.00]
    ),
    "zjet": np.linspace(0.2, 1, 11),
    "zjet_breit": np.linspace(0.2, 1, 11),
    "zjet_centauro": np.linspace(0.2, 1, 11),
    "Delta_zjet": np.linspace(-0.5, 0.5, 11),
    "jet_centauro_pt": np.logspace(np.log10(0.01), np.log10(30), 7),
}


def get_log(var):
    if "pt" in var:
        return True, True
    # if 'pt' in var:
    #     return False, False
    if "deltaphi" in var:
        return True, True
    if "tau" in var:
        return False, False
    if "zjet" in var:
        return False, False
    if "eec" in var:
        return False, False
    if "theta" in var:
        return True, False
    else:
        print(f"ERROR: {var} not present!")


def get_ylim(var):
    if var == "jet_centauro_pt":
        return 1e-3, 8
    if var == "zjet_centauro":
        return 0, 4
    if var == "jet_pt":
        # return 1e-5, 1
        return 1e-5, 12
    if var == "jet_breit_pt":
        return 1e-4, 10
    if "deltaphi" in var:
        return 1e-3, 350
    if "tau" in var:
        return 0, 1.2
    if var == "zjet":
        return 0, 10
    if var == "zjet_breit":
        return 0, 3
    if var == "Delta_zjet":
        return 0, 9
    if "eec" in var:
        # return 0, 0.35
        return 0, 4.7
    if "theta" in var:
        return 0, 2.5
    else:
        print("ERROR")


class ObservableInfo:
    def __init__(self, var):
        self.var = var
        self.name = observable_names[var]
        self.binning = dedicated_binning[var]
        self.logx, self.logy = get_log(var)
        self.ylow, self.yhigh = get_ylim(var)


class ScalarFormatterClass(mtick.ScalarFormatter):
    # https://www.tutorialspoint.com/show-decimal-places-and-scientific-notation-on-the-axis-of-a-matplotlib-plot
    def _set_format(self):
        self.format = "%1.2f"


def LoadFromROOT(file_name, var_name, q2_bin=0):
    with uproot.open(file_name) as f:
        if b"DIS_JetSubs;1" in f.keys():
            # Predictions from rivet
            hist = f[b"DIS_JetSubs;1"]
        else:
            hist = f
        if q2_bin == 0:
            var, bins = hist[var_name].numpy()
            # print(bins)
        else:  # 2D slice of histogram
            var = hist[var_name + "2D"].numpy()[0][:, q2_bin - 1]
            bins = hist[var_name + "2D"].numpy()[1][0][0]

        norm = 0
        for iv, val in enumerate(var):
            norm += val * abs(bins[iv + 1] - bins[iv])
    return var


def SetStyle():
    from matplotlib import rc

    rc("text", usetex=True)

    import matplotlib as mpl

    rc("font", family="serif")
    rc("font", size=22)
    rc("xtick", labelsize=15)
    rc("ytick", labelsize=14)
    rc("legend", fontsize=15)

    # #
    mpl.rcParams.update({"font.size": 19})
    # mpl.rcParams.update({'legend.fontsize': 18})
    mpl.rcParams["text.usetex"] = False
    mpl.rcParams.update({"xtick.labelsize": 18})
    mpl.rcParams.update({"ytick.labelsize": 18})
    mpl.rcParams.update({"axes.labelsize": 18})
    mpl.rcParams.update({"legend.frameon": False})

    import mplhep as hep

    hep.set_style(hep.style.CMS)
    hep.style.use("CMS")


def SetGrid(ratio=True):
    # fig = plt.figure(figsize=(9, 9))
    fig = plt.figure(figsize=(12, 12))
    if ratio:
        gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1])
        gs.update(wspace=0.025, hspace=0.1)
    else:
        gs = gridspec.GridSpec(1, 1)
    return fig, gs


def FormatFig(
    xlabel,
    ylabel,
    ax0,
    xpos=0.8,
    ypos=0.95,
    show_phasespace=True,
    show_label=True,
):
    # Limit number of digits in ticks
    # y_loc, _ = plt.yticks()
    # y_update = ['%.1f' % y for y in y_loc]
    # plt.yticks(y_loc, y_update)
    if "Breit" in xlabel:
        xlabel_strip = xlabel.replace(" Breit frame", "")
        ylabel_strip = ylabel.replace(" Breit frame", "")
        ax0.set_xlabel(xlabel_strip, fontsize=24)
        ax0.set_ylabel(ylabel_strip)
    elif "Centauro" in xlabel:
        xlabel_strip = xlabel.replace(" Centauro", "")
        ylabel_strip = ylabel.replace(" Centauro", "")
        ax0.set_xlabel(xlabel_strip, fontsize=24)
        ax0.set_ylabel(ylabel_strip)
    else:
        ax0.set_xlabel(xlabel, fontsize=24)
        ax0.set_ylabel(ylabel)

    if show_label:
        text = r"$\bf{H1 Preliminary}$"
        WriteText(xpos, ypos, text, ax0, align="left")

    # Plots that aren't observables (e.g. loss curves) only get the H1 label
    if not show_phasespace:
        return

    second_text = r"$\mathrm{Unfolded\ single\ particle\ dataset}$"
    WriteText(xpos, ypos - 0.06, second_text, ax0, fontsize=18, align="left")

    phasespace_text = r"$Q^2>150~\mathrm{GeV}^2, 0.2<y<0.7$"
    if "Breit frame" in xlabel.strip():
        frame_text = "Breit Frame"
        phasespace_text += "\n" + r"$p_T^{jet} > 5~\mathrm{GeV}\ k_{T}, R = 1.0$"
    elif "Centauro" in xlabel.strip():
        frame_text = "Breit Frame"
        phasespace_text += "\n" + r"$z^{jet} > 0.2\ Centauro, R = 1.0$"
    elif "Delta z" in xlabel.strip():
        frame_text = "Lab + Breit Frame"
        phasespace_text += (
            "\n"
            + r"$p_T^{jet} > 10~\mathrm{GeV}\ k_{T}, R = 1.0$"
            + "\n"
            + r"$z^{jet} > 0.2\ Centauro, R = 1.0$"
        )
    else:
        frame_text = "Lab Frame"
        phasespace_text += "\n" + r"$p_T^{jet} > 10~\mathrm{GeV}\ k_{T}, R = 1.0$"

    WriteText(xpos, ypos - 0.15, frame_text, ax0, fontsize=18, align="left")
    WriteText(xpos, ypos - 0.25, phasespace_text, ax0, fontsize=18, align="left")


def WriteText(xpos, ypos, text, ax0, fontsize=25, align="center"):
    plt.text(
        xpos,
        ypos,
        text,
        horizontalalignment="center",
        verticalalignment="center",
        # fontweight='bold',
        transform=ax0.transAxes,
        fontsize=fontsize,
    )


def get_sample_name(base_name, dataset, extension="_prep.h5"):
    assert dataset in ["ep", "em"], (
        "ERROR: Datasets can only be positron (ep) or electron (em)"
    )
    if "sys" in base_name:
        sys_name = f"_{base_name.split('_')[-1]}"
        base_name = base_name.split("_")[0]
    else:
        sys_name = ""

    dataset = "Eplus0607" if dataset == "ep" else "Eminus06"
    sample_name = f"{base_name}_{dataset}{sys_name}{extension}"

    if hvd.rank() == 0:
        print(f"sample name: {sample_name}")
    return sample_name


def LoadJson(file_name, base_path="../JSON"):
    JSONPATH = os.path.join(base_path, file_name)
    return yaml.safe_load(open(JSONPATH))


def SaveJson(data, file_name, base_path="../JSON"):
    JSONPATH = os.path.join(base_path, file_name)
    with open(JSONPATH, "w") as f:
        json.dump(data, f, indent=4)


def make_error_boxes(
    ax, xdata, ydata, xerror, yerror, facecolor="r", edgecolor="None", alpha=0.5
):
    # Loop over data points; create box from errors at each point
    errorboxes = [
        Rectangle((x - xe[0], y - ye[0]), xe.sum(), ye.sum())
        for x, y, xe, ye in zip(xdata, ydata, xerror.T, yerror.T)
    ]

    # Create patch collection with specified colour/alpha
    pc = PatchCollection(
        errorboxes, facecolor=facecolor, alpha=alpha, edgecolor=edgecolor
    )

    # Add collection to axes
    ax.add_collection(pc)

    # Plot errorbars
    ax.errorbar(xdata, ydata, xerr=xerror, yerr=yerror, fmt="None", ecolor="k")


def PlotRoutine(
    feed_dict,
    xlabel="",
    ylabel="",
    reference_name="gen",
    plot_ratio=False,
    show_phasespace=True,
    show_label=True,
):
    if plot_ratio:
        assert reference_name in feed_dict.keys(), (
            "ERROR: Don't know the reference distribution"
        )

    fig, gs = SetGrid(ratio=plot_ratio)
    ax0 = plt.subplot(gs[0])
    if plot_ratio:
        plt.xticks(fontsize=0)
        ax1 = plt.subplot(gs[1], sharex=ax0)

    for ip, plot in enumerate(feed_dict.keys()):
        ax0.plot(
            feed_dict[plot],
            label=plot,
            linewidth=2,
            linestyle=line_style[plot],
            color=colors[plot],
        )
        if reference_name != plot and plot_ratio:
            ratio = 100 * np.divide(
                feed_dict[reference_name] - feed_dict[plot], feed_dict[reference_name]
            )
            ax1.plot(ratio, color=colors[plot], linewidth=2, linestyle=line_style[plot])

    ax0.legend(loc="best", fontsize=16, ncol=1)
    if plot_ratio:
        FormatFig(
            xlabel="",
            ylabel=ylabel,
            ax0=ax0,
            show_phasespace=show_phasespace,
            show_label=show_label,
        )
        plt.ylabel("Difference. (%)")
        plt.xlabel(xlabel)
        plt.axhline(y=0.0, color="r", linestyle="--", linewidth=1)
        plt.axhline(y=10, color="r", linestyle="--", linewidth=1)
        plt.axhline(y=-10, color="r", linestyle="--", linewidth=1)
        plt.ylim([-100, 100])

    else:
        FormatFig(
            xlabel=xlabel,
            ylabel=ylabel,
            ax0=ax0,
            show_phasespace=show_phasespace,
            show_label=show_label,
        )

    return fig, ax0


def ScatterRoutine(feed_dict, xlabel="", ylabel=""):
    # feed_dict: label -> (x, y), drawn as points
    fig, gs = SetGrid(ratio=False)
    ax0 = plt.subplot(gs[0])

    for plot in feed_dict:
        ax0.scatter(*feed_dict[plot], label=plot, color=colors[plot])

    ax0.legend(loc="upper left", fontsize=18, ncol=1)
    FormatFig(xlabel=xlabel, ylabel=ylabel, ax0=ax0)

    return fig, ax0


def shifted_bin_centers(binning, shift, logx=False):
    """Bin centers moved sideways by shift, in units of half the bin width as seen on the axis"""
    low, high = binning[:-1], binning[1:]
    centers = 0.5 * (low + high)
    if logx:
        # A bin starting at 0 has no width on a log axis: use half its center as the lower edge
        low = np.where(low > 0, low, centers / 2)
        return centers * np.sqrt(high / low) ** shift
    return centers + shift * 0.5 * (high - low)


def HistRoutine(
    feed_dict,
    xlabel="",
    ylabel="",
    reference_name="data",
    logy=False,
    logx=False,
    binning=None,
    label_loc="best",
    plot_ratio=True,
    weights=None,
    uncertainty=None,
    stat_uncertainty=None,
    show_stat_points=None,
    show_top_band=False,
    ratio_label="Pred./Ref.",
    show_points=False,
):
    """
    Generate a histogram plot with optional ratio and uncertainties.

    Args:
        feed_dict (dict): Dictionary containing data to be plotted.
        xlabel (str): Label for the x-axis.
        ylabel (str): Label for the y-axis.
        reference_name (str): Key in feed_dict used as the reference distribution.
        logy (bool): Whether to use a logarithmic scale on the y-axis.
        logx (bool): Whether to use a logarithmic scale on the x-axis.
        binning (array-like): Bin edges for the histograms.
        label_loc (str): Location of the legend.
        plot_ratio (bool): Whether to plot the ratio to the reference distribution.
        weights (dict): Optional weights for each distribution in feed_dict.
        uncertainty (array-like): Optional uncertainties for the ratio plot.
        show_top_band (bool): Also draw the uncertainty band around the reference in the top panel.
        ratio_label (str): Y axis label of the ratio panel.
        show_points (bool): Draw the models as points, shifted within each bin, instead of histograms.

    Returns:
        fig, ax0: The generated figure and main axis.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from utils import SetGrid, FormatFig

    assert reference_name in feed_dict, (
        "ERROR: Reference distribution not found in feed_dict."
    )

    # Default styles for plots
    ref_plot_style = {"histtype": "stepfilled", "alpha": 0.2}
    data_plot_style = {"histtype": "step", "alpha": 0.2}
    other_plot_style = {"histtype": "step", "linewidth": 2}

    # Set up the figure and axes
    fig, gs = SetGrid(ratio=plot_ratio)
    ax0 = plt.subplot(gs[0])

    if plot_ratio:
        ax1 = plt.subplot(gs[1], sharex=ax0)
        ax0.xaxis.set_visible(False)

    # Define binning if not provided
    if binning is None:
        binning = np.linspace(
            np.quantile(feed_dict[reference_name], 0.01),
            np.quantile(feed_dict[reference_name], 0.99),
            50,
        )

    xaxis = 0.5 * (binning[:-1] + binning[1:])  # Bin centers

    # Compute reference histogram
    ref_weights = weights[reference_name] if weights else None
    reference_hist, _ = np.histogram(
        feed_dict[reference_name], bins=binning, density=True, weights=ref_weights
    )

    max_y = 0
    # Plot each distribution

    for plot_name, data in feed_dict.items():
        # plot_style = ref_plot_style if plot_name == reference_name else other_plot_style
        if "data" in plot_name.lower():
            plot_style = data_plot_style

        elif "Rapgap_closure" in plot_name:
            plot_style = ref_plot_style
        else:
            plot_style = other_plot_style

        plot_weights = weights[plot_name] if weights else None

        # if plot_name == reference_name:
        if "data" in plot_name.lower():
            dist, _ = np.histogram(
                data, bins=binning, density=True, weights=plot_weights
            )
            bin_centers = (binning[:-1] + binning[1:]) / 2
            errors_low = dist * (1 - stat_uncertainty)
            errors_high = dist * (1 + stat_uncertainty)
            errors = [dist - errors_low, errors_high - dist]  # Asymmetric error bars
            ax0.errorbar(
                bin_centers,
                dist,
                yerr=errors,
                fmt="o",
                color="black",
                label=options.name_translate[plot_name],
                markersize=10 if show_points else 8,
                capsize=3 if show_top_band else None,
                zorder=3,
            )
        elif show_points:
            dist, _ = np.histogram(
                data, bins=binning, density=True, weights=np.asarray(plot_weights)
            )
            x_points = shifted_bin_centers(binning, options.xaxis_disp[plot_name], logx)
            point_style = dict(
                marker=options.markers[plot_name],
                color=options.colors[plot_name],
                linestyle="None",
                markersize=13,
                markerfacecolor="none",
                markeredgewidth=2.5,
                zorder=3,
            )
            ax0.plot(
                x_points, dist, label=options.name_translate[plot_name], **point_style
            )
        else:
            dist, _, _ = ax0.hist(
                data,
                bins=binning,
                density=True,
                weights=plot_weights,
                label=options.name_translate[plot_name],
                color=options.colors[plot_name],
                **plot_style,
            )

        max_y = max(max_y, np.max(dist))

        # Plot ratio if applicable
        if plot_ratio and plot_name != reference_name:
            ratio = np.ma.divide(dist, reference_hist).filled(0)

            if show_points:
                ax1.plot(x_points, ratio, **point_style)
            else:
                bin_edges = np.zeros(len(binning))
                for i in range(len(binning)):
                    bin_edges[i] = binning[i]

                # Create extended ratio array for steps-post style
                extended_ratio = np.zeros(len(bin_edges))
                for i in range(len(ratio)):
                    extended_ratio[i] = ratio[i]

                ax1.plot(
                    bin_edges,
                    extended_ratio,
                    color=options.colors[plot_name],
                    drawstyle="steps-post",
                    linestyle="-",
                    lw=3,
                    ms=10,
                    markerfacecolor="none",
                    markeredgewidth=3,
                )

            # Add uncertainties
            if uncertainty is not None:
                for ibin in range(len(binning) - 1):
                    xup = binning[ibin + 1]
                    xlow = binning[ibin]
                    ax1.fill_between(
                        np.array([xlow, xup]),
                        1.0 + uncertainty[ibin],
                        1.0 - uncertainty[ibin],
                        alpha=0.1,
                        color="k",
                    )
                    # Overlay hatch using bar
                    ax1.bar(
                        (xlow + xup) / 2,
                        2 * uncertainty[ibin],
                        width=(xup - xlow),
                        bottom=1.0 - uncertainty[ibin],
                        hatch="//",
                        color="none",
                        edgecolor="grey",
                        label="Systematic Uncertainty",
                    )

    if show_top_band and uncertainty is not None:
        band = dict(
            x=xaxis,
            height=2 * uncertainty * reference_hist,
            width=np.diff(binning),
            bottom=reference_hist * (1 - uncertainty),
        )
        ax0.bar(**band, color="k", alpha=0.2)
        ax0.bar(**band, hatch="//", color="none", edgecolor="grey")

    ## draw data points at 1 with stat uncertainties on the bottom panel
    # Default (None) keeps the original behavior: only draw them when the reference is data
    if show_stat_points is None:
        show_stat_points = "data" in reference_name.lower()
    if show_stat_points:
        ax1.errorbar(
            xaxis,
            np.ones_like(xaxis),
            yerr=stat_uncertainty,
            marker="o",
            linestyle="None",
            markersize=10 if show_points else 8,
            color="black",
            capsize=3,
        )
    # Adjust y-axis scale
    if logy:
        ax0.set_yscale("log")
        ax0.set_ylim(1e-5, 10 * max_y)
    else:
        ax0.set_ylim(0, 1.3 * max_y)

    # Adjust x-axis scale
    if logx:
        ax0.set_xscale("log")
        if plot_ratio:
            ax1.set_xscale("log")
        if show_points and binning[0] == 0:
            # A log axis can't start at 0: leave room for the points of the first bin
            ax0.set_xlim(left=binning[1] / 4)

    # Add legend and format axes
    # ax0.legend(loc=label_loc, fontsize=16, ncol=2)
    ax0.legend(loc=label_loc, fontsize=20, ncol=1)

    if plot_ratio:
        FormatFig(xlabel=xlabel, ylabel=ylabel, ax0=ax0)
        ax1.set_ylabel(ratio_label, fontsize=20)
        ax1.axhline(y=1.0, color="r", linestyle="-", linewidth=1)
        ax1.set_ylim([0.5, 1.5])
        if "Breit" in xlabel:
            xlabel_strip = xlabel.replace(" Breit frame", "")
            ax1.set_xlabel(xlabel_strip)
        elif "Centauro" in xlabel:
            xlabel_strip = xlabel.replace(" Centauro", "")
            ax1.set_xlabel(xlabel_strip)
        else:
            ax1.set_xlabel(xlabel)
    else:
        FormatFig(xlabel=xlabel, ylabel=ylabel, ax0=ax0)

    return fig, ax0


def FormatFigPart(xlabel, ylabel, ax0, xpos=0.8, ypos=0.95):
    # Limit number of digits in ticks
    # y_loc, _ = plt.yticks()
    # y_update = ['%.1f' % y for y in y_loc]
    # plt.yticks(y_loc, y_update)
    if "Breit" in xlabel:
        xlabel_strip = xlabel.replace(" Breit frame", "")
        ylabel_strip = ylabel.replace(" Breit frame", "")
        ax0.set_xlabel(xlabel_strip, fontsize=24)
        ax0.set_ylabel(ylabel_strip)

    else:
        ax0.set_xlabel(xlabel, fontsize=24)
        ax0.set_ylabel(ylabel)

    text = r"$\bf{H1 Preliminary}$"
    WriteText(xpos, ypos, text, ax0, align="left")

    second_text = r"$\mathrm{Unfolded\ single\ particle\ dataset}$"
    WriteText(xpos, ypos - 0.06, second_text, ax0, fontsize=18, align="left")

    phasespace_text = r"$Q^2>150~\mathrm{GeV}^2, 0.2<y<0.7$"
    if "Breit frame" in xlabel.strip():
        frame_text = "Breit Frame"
    else:
        frame_text = "Lab Frame"

    WriteText(xpos, ypos - 0.15, frame_text, ax0, fontsize=18, align="left")
    WriteText(xpos, ypos - 0.25, phasespace_text, ax0, fontsize=18, align="left")


def HistRoutinePart(
    feed_dict,
    xlabel="",
    ylabel="",
    reference_name="data",
    logy=False,
    logx=False,
    binning=None,
    label_loc="best",
    plot_ratio=True,
    weights=None,
    uncertainty=None,
    stat_uncertainty=None,
    show_stat_points=None,
):
    """
    Generate a histogram plot with optional ratio and uncertainties.

    Args:
        feed_dict (dict): Dictionary containing data to be plotted.
        xlabel (str): Label for the x-axis.
        ylabel (str): Label for the y-axis.
        reference_name (str): Key in feed_dict used as the reference distribution.
        logy (bool): Whether to use a logarithmic scale on the y-axis.
        logx (bool): Whether to use a logarithmic scale on the x-axis.
        binning (array-like): Bin edges for the histograms.
        label_loc (str): Location of the legend.
        plot_ratio (bool): Whether to plot the ratio to the reference distribution.
        weights (dict): Optional weights for each distribution in feed_dict.
        uncertainty (array-like): Optional uncertainties for the ratio plot.

    Returns:
        fig, ax0: The generated figure and main axis.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from utils import SetGrid, FormatFigPart

    assert reference_name in feed_dict, (
        "ERROR: Reference distribution not found in feed_dict."
    )

    # Default styles for plots
    ref_plot_style = {"histtype": "stepfilled", "alpha": 0.2}
    data_plot_style = {"histtype": "step", "alpha": 0.2}
    other_plot_style = {"histtype": "step", "linewidth": 2}

    # Set up the figure and axes
    fig, gs = SetGrid(ratio=plot_ratio)
    ax0 = plt.subplot(gs[0])

    if plot_ratio:
        ax1 = plt.subplot(gs[1], sharex=ax0)
        ax0.xaxis.set_visible(False)

    # Define binning if not provided
    if binning is None:
        binning = np.linspace(
            np.quantile(feed_dict[reference_name], 0.01),
            np.quantile(feed_dict[reference_name], 0.99),
            50,
        )

    xaxis = 0.5 * (binning[:-1] + binning[1:])  # Bin centers

    # Compute reference histogram
    ref_weights = weights[reference_name] if weights else None
    reference_hist, _ = np.histogram(
        feed_dict[reference_name], bins=binning, density=True, weights=ref_weights
    )

    max_y = 0
    # Plot each distribution

    for plot_name, data in feed_dict.items():
        # plot_style = ref_plot_style if plot_name == reference_name else other_plot_style
        if "data" in plot_name.lower():
            plot_style = data_plot_style

        elif "Rapgap_closure" in plot_name:
            plot_style = ref_plot_style
        else:
            plot_style = other_plot_style

        plot_weights = weights[plot_name] if weights else None

        # if plot_name == reference_name:
        if "data" in plot_name.lower():
            dist, _ = np.histogram(
                data, bins=binning, density=True, weights=plot_weights
            )
            bin_centers = (binning[:-1] + binning[1:]) / 2
            errors_low = dist * (1 - stat_uncertainty)
            errors_high = dist * (1 + stat_uncertainty)
            errors = [dist - errors_low, errors_high - dist]  # Asymmetric error bars
            ax0.errorbar(
                bin_centers,
                dist,
                yerr=errors,
                fmt="o",
                color="black",
                label=options.name_translate[plot_name],
                markersize=8,
            )
        else:
            dist, _, _ = ax0.hist(
                data,
                bins=binning,
                density=True,
                weights=plot_weights,
                label=options.name_translate[plot_name],
                color=options.colors[plot_name],
                **plot_style,
            )

        max_y = max(max_y, np.max(dist))

        # Plot ratio if applicable
        if plot_ratio and plot_name != reference_name:
            ratio = np.ma.divide(dist, reference_hist).filled(0)

            bin_edges = np.zeros(len(binning))
            for i in range(len(binning)):
                bin_edges[i] = binning[i]

            # Create extended ratio array for steps-post style
            extended_ratio = np.zeros(len(bin_edges))
            for i in range(len(ratio)):
                extended_ratio[i] = ratio[i]

            ax1.plot(
                bin_edges,
                extended_ratio,
                color=options.colors[plot_name],
                drawstyle="steps-post",
                linestyle="-",
                lw=3,
                ms=10,
                markerfacecolor="none",
                markeredgewidth=3,
            )

            # Add uncertainties
            if uncertainty is not None:
                for ibin in range(len(binning) - 1):
                    xup = binning[ibin + 1]
                    xlow = binning[ibin]
                    ax1.fill_between(
                        np.array([xlow, xup]),
                        1.0 + uncertainty[ibin],
                        1.0 - uncertainty[ibin],
                        alpha=0.1,
                        color="k",
                    )
                    # Overlay hatch using bar
                    ax1.bar(
                        (xlow + xup) / 2,
                        2 * uncertainty[ibin],
                        width=(xup - xlow),
                        bottom=1.0 - uncertainty[ibin],
                        hatch="//",
                        color="none",
                        edgecolor="grey",
                        label="Systematic Uncertainty",
                    )

    grey_patch = Patch(
        facecolor="grey",
        alpha=0.5,
        hatch="//",
        edgecolor="black",
        label="Systematic Uncertainty",
    )

    ## draw data points at 1 with stat uncertainties on the bottom panel
    # Default (None) keeps the original behavior: only draw them when the reference is data
    if show_stat_points is None:
        show_stat_points = "data" in reference_name.lower()
    if show_stat_points:
        ax1.errorbar(
            xaxis,
            np.ones_like(xaxis),
            yerr=stat_uncertainty,
            marker="o",
            linestyle="None",
            markersize=8,
            color="black",
            capsize=3,
        )
    # Adjust y-axis scale
    if logy:
        ax0.set_yscale("log")
        ax0.set_ylim(1e-5, 10 * max_y)
    else:
        ax0.set_ylim(0, 1.3 * max_y)

    # Adjust x-axis scale
    if logx:
        ax0.set_xscale("log")
        if plot_ratio:
            ax1.set_xscale("log")

    # Add legend and format axes
    # ax0.legend(loc=label_loc, fontsize=16, ncol=2)
    handles, labels = ax0.get_legend_handles_labels()
    handles.append(grey_patch)
    labels.append("Systematic Uncertainty")
    ax0.legend(handles, labels, loc=label_loc, fontsize=20, ncol=1)

    # ax0.legend(loc=label_loc, fontsize=20, ncol=1)

    if plot_ratio:
        FormatFigPart(xlabel=xlabel, ylabel=ylabel, ax0=ax0)
        ax1.set_ylabel("Pred./Ref.")
        ax1.axhline(y=1.0, color="r", linestyle="-", linewidth=1)
        ax1.set_ylim([0.5, 1.5])
        if "Breit" in xlabel:
            xlabel_strip = xlabel.replace(" Breit frame", "")
            ax1.set_xlabel(xlabel_strip)
        else:
            ax1.set_xlabel(xlabel)
    else:
        FormatFigPart(xlabel=xlabel, ylabel=ylabel, ax0=ax0)

    return fig, ax0


def setup_gpus(local_rank):
    gpus = tf.config.experimental.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus:
        tf.config.experimental.set_visible_devices(gpus[local_rank], "GPU")


def undo_standardizing(flags, dataloaders):
    # Undo preprocessing
    for mc in dataloaders:
        if flags.reco:
            dataloaders[mc].part, dataloaders[mc].event = dataloaders[
                mc
            ].revert_standardize(
                dataloaders[mc].reco[0],
                dataloaders[mc].reco[1],
                dataloaders[mc].reco[-1],
            )
            dataloaders[mc].mask = dataloaders[mc].reco[-1]
            del dataloaders[mc].reco
        else:
            dataloaders[mc].part, dataloaders[mc].event = dataloaders[
                mc
            ].revert_standardize(
                dataloaders[mc].gen[0], dataloaders[mc].gen[1], dataloaders[mc].gen[-1]
            )
            dataloaders[mc].mask = dataloaders[mc].gen[-1]
            del dataloaders[mc].gen

        gc.collect()


# def get_sample_names(
#     use_sys,
#     sys_list=["sys0", "sys1", "sys5", "sys7", "sys11"],
#     nominal="Rapgap",
#     period="Eplus0607",
# ):
#     mc_file_names = {
#         "Rapgap": f"Rapgap_{period}_prep.h5",
#         "Djangoh": f"Djangoh_{period}_prep.h5",
#     }

#     if use_sys:
#         for sys in sys_list:
#             mc_file_names[f"{sys}"] = f"{nominal}_{period}_{sys}_prep.h5"
#     return mc_file_names


def iter_step_tag(niters, steps):
    """File name tag for the evaluated iterations and steps, e.g. iter0to3_step2 or iter0-4-7_step1-2"""
    niters = sorted(set(niters))
    # Checking if niters is a continuous list
    if len(niters) > 1 and niters == list(range(niters[0], niters[-1] + 1)):
        # Every iteration from the first to the last: write it as a range
        iter_str = f"{niters[0]}to{niters[-1]}"
    else:
        iter_str = "-".join(str(i) for i in niters)
    steps = "-".join(str(s) for s in sorted(set(steps)))
    return f"iter{iter_str}_step{steps}"


def get_version(dataset, flags, opt):
    version = opt["NAME"]
    if "sys" in dataset:
        match = re.search(r"sys(\d+)", dataset)
        version += f"_sys{match.group(1)}"
    if "Djangoh" in dataset:
        # Djangoh used for model uncertainty
        version += "_sys_model"
    version += f"_{flags.dataset}"
    if getattr(flags, "jobNum", -1) != -1:
        version += f"_job{flags.jobNum}"
    if flags.load_pretrain:
        version += "_pretrained"
    return version


def evaluate_model(
    flags,
    opt,
    dataset,
    dataloaders,
    niter=None,
    step=2,
    version=None,
    bootstrap=False,
    nboot=0,
    mfold=None,
    gather=True,
):
    """Evaluate the OmniFold model of iteration niter (default flags.niter) and step (1 or 2).
    Step 1 gives the reco-level ratio, set to 1 for events failing reco.
    Pass a Multifold built with PrepareModel() as mfold to reuse it between checkpoints.
    With gather=False, only this rank's weights are returned (no collective call)"""
    if niter is None:
        niter = flags.niter
    if version is None:
        version = get_version(dataset, flags, opt)

    model_name = "{}/OmniFold_{}_iter{}_step{}/checkpoint".format(
        flags.weights, version, niter, step
    )
    if bootstrap:
        model_name = "{}/OmniFold_{}_iter{}_step{}_strap{}/checkpoint".format(
            flags.weights, version, niter, step, nboot
        )

    if hvd.rank() == 0:
        print(f"version: {version}")
        print(f"model name: {model_name}")
        print("Loading model {}".format(model_name))

    if mfold is None:
        from omnifold import Multifold

        mfold = Multifold(version=version, verbose=hvd.rank() == 0)
        mfold.PrepareModel()

    if step == 1:
        mfold.model1.load_weights(model_name).expect_partial()
        unfolded_weights = mfold.reweight(
            dataloaders[dataset].reco, mfold.model1_ema, batch_size=1000
        )
        # Same as RunStep1 in omnifold.py: no update for events without reco
        unfolded_weights[~dataloaders[dataset].pass_reco] = 1.0
    else:
        mfold.model2.load_weights(model_name).expect_partial()
        unfolded_weights = mfold.reweight(
            dataloaders[dataset].gen, mfold.model2_ema, batch_size=1000
        )
    if not gather:
        return unfolded_weights
    return hvd.allgather(tf.constant(unfolded_weights)).numpy()
