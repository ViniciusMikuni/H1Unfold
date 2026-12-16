"""
plot_from_batches.py

Memory-efficient version of plot_part_from_file.py for EEC observables.
Instead of loading all events at once, it reads multiple batch h5 files
(e.g. Rapgap_Eplus0607_unfolded_4_centauro_boot_batch0000.h5, batch0001.h5, ...)
and accumulates weighted histograms across them.

Systematics are calculated and applied exactly as in plot_part_from_file.py
(plot_part_observable in plot_utils.py):
  - nominal         = Rapgap   mc_weights * weights        (density)
  - nominal_closure = Djangoh  mc_weights only             (density)
  - For 'Rapgap' sys source : closure_weights, reference = nominal_closure
  - For all other sys sources: weights,        reference = nominal
  - Per-source uncertainty: (sys_hist / ref_hist - 1)^2
  - Bootstrap stat uncertainty: std / mean over bootstrap replicas
  - total_unc = sqrt( sum of squared uncertainties )

Plot style uses utils.HistRoutinePart (same as plot_part_from_file.py).
"""

import argparse
import glob
import os

import numpy as np
import h5py as h5
import matplotlib.pyplot as plt
import uproot

import utils
import options
from utils import ObservableInfo

utils.SetStyle()

var_names = ['deltaphi', 'jet_pt', 'jet_breit_pt', 'jet_tau10', 'zjet', 'zjet_breit']#, 'eec', 'theta']
# var_names = ['deltaphi']#, 'eec', 'theta']
# Only present in batch files made with save_unfolded_weights.py --centauro
centauro_var_names = ['zjet_centauro', 'jet_centauro_pt', 'Delta_zjet']


def get_valid_mask(fh5, var, values):
    """
    Mask selecting the entries of `values` (fh5[var][:]) that enter the histogram.
      - Centauro per-jet observables: jets with zjet_centauro > 0.2
      - Delta_zjet (per event): events where both kt and Centauro found a jet (not NaN)
      - Other per-jet observables: jets with jet_pt > 0
      - Other per-event observables: all events
    """
    if var == 'Delta_zjet':
        return ~np.isnan(values)
    if 'centauro' in var:
        return fh5['zjet_centauro'][:] > 0.2
    if values.ndim == 2:
        return fh5['jet_pt'][:] > 0
    return np.ones(values.shape, dtype=bool)


# ---------------------------------------------------------------------------
# Batch file discovery
# ---------------------------------------------------------------------------

def get_batch_files(data_folder, period, batch_tag, suffix,
                    use_sys, sys_list=None, nominal='Rapgap',
                    reco=False, data_suffix=None, bootstrap=False,
                    QED_corrections=False):
    """
    Return a dict mapping dataset label -> sorted list of batch h5 file paths.

    File naming convention (example, batch_tag = iter0to8_step1-2):
      Rapgap_Eplus0607_unfolded_iter0to8_step1-2_boot_batch0000.h5
      Rapgap_Eplus0607_sys0_unfolded_iter0to8_step1-2_batch0000.h5
      Djangoh_Eplus0607_unfolded_iter0to8_step1-2_reco_batch0000.h5
      data_Eplus0607_reco_batch0000.h5  (reco mode, data only)
      Rapgap_Eplus0607_NoRad_batch0000.h5
    Data and NoRad don't go through evaluate.py, so they have no "_unfolded_<batch_tag>"
    """
    if sys_list is None:
        sys_list = ['sys0', 'sys1', 'sys5', 'sys7', 'sys11']

    reco_string = "_reco" if reco else ""

    def _glob(base_name, use_bootstrap=False, unfolded=True):
        bootstrap_string = "_boot" if use_bootstrap else ""
        unfolded_string = f"_unfolded_{batch_tag}" if unfolded else ""
        pattern = os.path.join(
            data_folder,
            f'{base_name}{unfolded_string}{reco_string}{bootstrap_string}_batch*.h5'
        )
        files = sorted(glob.glob(pattern))
        return files

    batch_files = {
        'Rapgap':  _glob(f'Rapgap_{period}', use_bootstrap=bootstrap),
        'Djangoh': _glob(f'Djangoh_{period}'),
    }

    if reco:
        if data_suffix is None:
            data_suffix = suffix.replace('boot', 'reco')
        data_pattern = os.path.join(
            data_folder,
            f'data_{period}_{data_suffix}_batch*.h5'
        )
        batch_files['data'] = sorted(glob.glob(data_pattern))

    if use_sys:
        for sys in sys_list:
            batch_files[sys] = _glob(f'{nominal}_{period}_{sys}')
    if QED_corrections:
        # Gen-level MC without QED radiation, for the binned QED corrections
        batch_files['NoRad'] = _glob(f'{nominal}_{period}_NoRad', unfolded=False)
    return batch_files


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Memory-efficient EEC plot from batch h5 files.'
    )
    parser.add_argument('--data_folder', default='/pscratch/sd/v/vmikuni/H1v2/h5',
                        help='Folder containing the batch h5 files')
    parser.add_argument('--config', default='config_general.json',
                        help='Basic config file containing general options')
    parser.add_argument('--plot_folder', default='../plots',
                        help='Folder to store plots')
    parser.add_argument('--period', default='Eplus0607',
                        help='Data-taking period string in file names')
    parser.add_argument('--suffix', default='boot',
                        help='Middle suffix in batch file names (e.g. boot)')
    parser.add_argument('--data_suffix', default=None,
                        help='Suffix for data batch file names in reco mode (e.g. reco). '
                             'Defaults to <suffix-without-_boot>_reco if not set.')
    parser.add_argument('--reco', action='store_true', default=False,
                        help='Plot reco level results')
    parser.add_argument('--sys', action='store_true', default=False,
                        help='Load systematic variations')
    parser.add_argument('--blind', action='store_true', default=False,
                        help='Show results based on closure instead of data')
    parser.add_argument('--niter', type=int, default=4,
                        help='OmniFold iteration to plot')
    parser.add_argument('--step', type=int, choices=[1, 2], default=2,
                        help='OmniFold step to plot. Step 1 only exists at iteration 0')
    parser.add_argument('--batch_tag', default="iter0to8_step1-2",
                        help='Iteration/step tag in the batch file names, as written by '
                             'save_unfolded_weights.py (default: iter0to8_step1-2)')
    parser.add_argument('--bootstrap', action='store_true', default=False,
                        help='Compute stat uncertainty from bootstrap replicas in batch files')
    parser.add_argument('--nboot', type=int, default=50,
                        help='Number of bootstrap replicas (weights1..weightsN) in the files')
    parser.add_argument('--eec', action='store_true', default=False,
                        help='Use eec mask and E_wgt (EEC mode)')
    parser.add_argument('--pythia', default=None,
                        help='Path to Pythia ROOT file with tree "jets" for theory curve')
    parser.add_argument('--verbose', action='store_true', default=False,
                        help='Increase print level')
    parser.add_argument('--QEDcorrections', action='store_true', default=False,
                        help='Apply binned QED corrections (NoRad / nominal Rapgap at gen level) '
                             'to the unfolded data')
    parser.add_argument('--plot_NoRad', action='store_true', default=False,
                        help='Also plot the gen-level Rapgap histogram without QED radiation (not in reco mode)')
    flags = parser.parse_args()

    if flags.blind and flags.reco and flags.sys:
        raise ValueError('Systematics are not available for blinded reco plots')
    if flags.step == 1 and flags.niter != 0:
        parser.error('step 1 is only evaluated at iteration 0')
    if flags.bootstrap and flags.step == 1:
        parser.error('bootstrap models are only evaluated for step 2')
    return flags


# ---------------------------------------------------------------------------
# Normalisation helper
# ---------------------------------------------------------------------------
def to_density(counts, binning):
    """Normalise raw counts to unit-area density histogram."""
    bin_widths = np.diff(binning)
    total = np.sum(counts)
    if total <= 0:
        return counts.copy()
    return counts / (total*bin_widths)
# ---------------------------------------------------------------------------
# Per-file histogram accumulation helpers
# ---------------------------------------------------------------------------

def _accumulate_eec_file(fh5, binning, weight_keys, include_E_wgt):
    """
    Accumulate EEC histograms from one open h5 file (read fully).

    weight_keys : list of (label, h5_key_or_None)
        If h5_key_or_None is not None: weight = mc_weights * fh5[h5_key]
        If h5_key_or_None is None:     weight = mc_weights only
    include_E_wgt : bool
        Multiply pair weights by E_wgt (for plot feed_dict, not systematics).

    Returns dict label -> raw count array of shape (n_bins,).
    """
    n_bins = len(binning) - 1
    out = {lbl: np.zeros(n_bins) for lbl, _ in weight_keys}

    eec_vals = fh5['eec'][:]      # (N, P)
    E_wgt_vals = fh5['E_wgt'][:]  # (N, P)
    mc_w = fh5['mc_weights'][:]   # (N,)
    valid = eec_vals != -100      # (N, P)

    for lbl, wk in weight_keys:
        if wk is not None and wk in fh5:
            event_w = mc_w * fh5[wk][:]
        else:
            event_w = mc_w.copy()

        if include_E_wgt:
            pair_w = event_w[:, None] * E_wgt_vals
        else:
            pair_w = np.broadcast_to(event_w[:, None], eec_vals.shape).copy()

        out[lbl] += np.histogram(eec_vals[valid], bins=binning,
                                 weights=pair_w[valid])[0]

    return out


def _accumulate_jet_file(fh5, var, binning, weight_keys):
    """
    Accumulate jet-observable histograms from one open h5 file (read fully).
    Same interface as _accumulate_eec_file (minus include_E_wgt).
    """
    n_bins = len(binning) - 1
    out = {lbl: np.zeros(n_bins) for lbl, _ in weight_keys}

    values = fh5[var][:]        # (N, J) or (N,)
    mc_w = fh5['mc_weights'][:] # (N,)

    per_jet = values.ndim == 2
    valid = get_valid_mask(fh5, var, values)
    flat_vals = values[valid]

    for lbl, wk in weight_keys:
        if wk is not None and wk in fh5:
            event_w = mc_w * fh5[wk][:]
        else:
            event_w = mc_w.copy()

        if per_jet:
            flat_w = np.broadcast_to(event_w[:, None], values.shape).copy()[valid]
        else:
            flat_w = event_w[valid]

        out[lbl] += np.histogram(flat_vals, bins=binning, weights=flat_w)[0]

    return out


# ---------------------------------------------------------------------------
# Multi-file accumulation (iterates over batch file list)
# ---------------------------------------------------------------------------

def accumulate_histograms(file_list, var, binning, weight_keys,
                          eec_mode=False, include_E_wgt=False, verbose=False):
    """
    Iterate over a list of batch h5 files and accumulate weighted histograms.

    Returns dict: label -> raw count array of shape (n_bins,)
    """
    n_bins = len(binning) - 1
    totals = {lbl: np.zeros(n_bins) for lbl, _ in weight_keys}

    for fpath in file_list:
        with h5.File(fpath, 'r') as fh5:
            n_events = fh5['mc_weights'].shape[0]
            if verbose:
                print(f'  {os.path.basename(fpath)}  ({n_events} events)')
            if eec_mode:
                batch = _accumulate_eec_file(fh5, binning, weight_keys, include_E_wgt)
            else:
                batch = _accumulate_jet_file(fh5, var, binning, weight_keys)
        for lbl in totals:
            totals[lbl] += batch[lbl]

    return totals


def accumulate_bootstrap_histograms(file_list, var, binning, nboot, iter_step_string,
                                    eec_mode=False, include_E_wgt=False,
                                    verbose=False):
    """
    Accumulate one histogram per bootstrap replica
    (weights1{iter_step_string} .. weightsN{iter_step_string}, iter_step_string = _iter{i}_step2)
    across all batch files.

    Returns array of shape (nboot, n_bins) with raw counts.
    """
    n_bins = len(binning) - 1
    boot_counts = np.zeros((nboot, n_bins))

    for fpath in file_list:
        with h5.File(fpath, 'r') as fh5:
            n_events = fh5['mc_weights'].shape[0]
            if verbose:
                print(f'  [bootstrap] {os.path.basename(fpath)}  ({n_events} events)')
            weight_keys = [
                (str(i), f'weights{i}{iter_step_string}')
                for i in range(1, nboot)
                if f'weights{i}{iter_step_string}' in fh5
            ]
            if eec_mode:
                batch = _accumulate_eec_file(fh5, binning, weight_keys, include_E_wgt)
            else:
                batch = _accumulate_jet_file(fh5, var, binning, weight_keys)

        for i in range(1, nboot):
            if str(i) in batch:
                boot_counts[i - 1] += batch[str(i)]

    return boot_counts


# ---------------------------------------------------------------------------
# Pythia theory prediction loader
# ---------------------------------------------------------------------------

def load_pythia_histogram(root_file, var, binning):
    import awkward as ak
    """
    Load a normalised density histogram for `var` from a Pythia ROOT file.

    The tree "jets" stores observables as flat arrays (e.g. jet_pt) with
    companion count arrays (e.g. njet_pt) giving the multiplicity per event.
    Returns (bin_centers, density_weights) suitable for feed_dict / weights_dict,
    or None if the variable is not present in the file.
    """
    with uproot.open(root_file) as f:
        tree = f['jets']
        if var not in tree.keys():
            return None
        vals = tree[var].array()  # flat or jagged array
        if vals.ndim == 2:
            vals = ak.flatten(vals)
    counts, _ = np.histogram(vals, bins=binning)
    bin_centers = 0.5 * (binning[:-1] + binning[1:])
    return bin_centers, counts


# ---------------------------------------------------------------------------
# Systematic breakdown plot
# ---------------------------------------------------------------------------

SYS_BREAKDOWN_STYLE = {
    'Total':       dict(label='Total', color='black', linestyle=':', linewidth=2),
    'Stat':        dict(label=options.sys_translate['stat'], color='tab:cyan', linestyle='-', linewidth=2),
    'non-closure': dict(label=options.sys_translate['closure'], color='tab:pink', linestyle='-', linewidth=2),
    'Djangoh':     dict(label=options.sys_translate['model'], color='saddlebrown', linestyle='-', linewidth=2),
    'sys0':        dict(label=options.sys_translate['sys_0'], color='tab:blue', linestyle='-', linewidth=2),
    'sys1':        dict(label=options.sys_translate['sys_1'], color='tab:orange', linestyle='-', linewidth=2),
    'sys5':        dict(label=options.sys_translate['sys_5'], color='tab:green', linestyle='-', linewidth=2),
    'sys7':        dict(label=options.sys_translate['sys_7'], color='tab:red', linestyle='-', linewidth=2),
    'sys11':       dict(label=options.sys_translate['sys_11'], color='tab:purple', linestyle='-', linewidth=2),
}


def plot_sys_breakdown(info, binning, deviations, total_unc, stat_unc, niter, step):
    """
    Size of each relative uncertainty per bin in %, and the total uncertainty
    (same total as the main plot: all sources and the stat uncertainty in quadrature).
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.stairs(100 * total_unc, binning, zorder=3, **SYS_BREAKDOWN_STYLE['Total'])

    for label, dev in deviations.items():
        ax.stairs(100 * np.abs(dev), binning, **SYS_BREAKDOWN_STYLE.get(label, {'label': label}))
    if np.any(stat_unc > 0):
        ax.stairs(100 * stat_unc, binning, **SYS_BREAKDOWN_STYLE['Stat'])

    if info.logx:
        ax.set_xscale('log')
    # Show the full binning, but let matplotlib pick the lower edge if a log axis would start at 0 (deltaphi)
    ax.set_xlim(binning[0] if binning[0] > 0 or not info.logx else None, binning[-1])
    ax.set_ylim(0, 110 * np.max(total_unc))
    ax.set_xlabel(info.name)
    ax.set_ylabel('Relative uncertainty [%]')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=16, frameon=False,
              title=f'Iteration {niter}', title_fontsize=20)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Per-variable plot function
# ---------------------------------------------------------------------------

def plot_observable(flags, var, batch_files, version):
    info = ObservableInfo(var)
    binning = info.binning
    bin_widths = np.diff(binning)
    bin_centers = 0.5 * (binning[:-1] + binning[1:])

    eec_mode = flags.eec and var in ('eec', 'theta')

    # Datasets of the chosen iteration/step end with e.g. _iter4_step2 in the batch files
    iter_step_string = f'_iter{flags.niter}_step{flags.step}'
    weight_name = f'closure_weights{iter_step_string}' if flags.blind else f'weights{iter_step_string}'
    if flags.blind:
        data_name = 'Rapgap_closure'
    elif flags.reco:
        data_name = 'Rapgap_unfolded'
    else:
        data_name = 'Data_unfolded'

    rapgap_files  = batch_files['Rapgap']
    djangoh_files = batch_files['Djangoh']

    # ------------------------------------------------------------------
    # Debug: summarise input files and event counts
    # ------------------------------------------------------------------
    if flags.verbose:
        print(f'\n=== {var} ===')
        for label, flist in batch_files.items():
            if not flist:
                print(f'  {label}: no files found')
                continue
            total_events = 0
            for fpath in flist:
                with h5.File(fpath, 'r') as fh5:
                    count_key = 'mc_weights' if label != 'data' else 'jet_pt'
                    total_events += fh5[count_key].shape[0]
            print(f'  {label}: {len(flist)} file(s), {total_events} events total')

    # ------------------------------------------------------------------
    # Accumulate raw histograms
    # ------------------------------------------------------------------

    # Rapgap: always collect mc, weights, and closure_weights separately
    # so we can replicate plot_part_observable's systematics exactly.
    if flags.verbose:
        print(f'Accumulating Rapgap ({var}) ...')
    rapgap_sys_keys = [
        ('mc',      None),
        ('weights', f'weights{iter_step_string}'),
        ('closure', f'closure_weights{iter_step_string}'),
    ]
    rapgap_sys = accumulate_histograms(
        rapgap_files, var, binning, rapgap_sys_keys,
        eec_mode=eec_mode, include_E_wgt=False, verbose=flags.verbose,
    )

    # For the plot feed_dict, include E_wgt in EEC mode
    if eec_mode:
        rapgap_plot_keys = [
            ('mc',       None),
            ('unfolded', weight_name),
        ]
        rapgap_plot = accumulate_histograms(
            rapgap_files, var, binning, rapgap_plot_keys,
            eec_mode=True, include_E_wgt=True, verbose=flags.verbose,
        )
    else:
        rapgap_plot = {
            'mc':       rapgap_sys['mc'],
            'unfolded': rapgap_sys['closure'] if flags.blind else rapgap_sys['weights'],
        }

    # Djangoh: mc only (for nominal_closure) + weights (for model uncertainty sys)
    if flags.verbose:
        print(f'Accumulating Djangoh ({var}) ...')
    djangoh_sys = accumulate_histograms(
        djangoh_files, var, binning, [('mc', None), ('weights', f'weights{iter_step_string}')],
        eec_mode=eec_mode, include_E_wgt=False, verbose=flags.verbose,
    )
    if eec_mode:
        djangoh_plot = accumulate_histograms(
            djangoh_files, var, binning, [('mc', None)],
            eec_mode=True, include_E_wgt=True, verbose=flags.verbose,
        )
    else:
        djangoh_plot = djangoh_sys

    # Systematic variation files
    sys_raw = {}
    if flags.sys:
        for sys_label, sfiles in batch_files.items():
            if sys_label in ('Rapgap', 'Djangoh', 'data', 'NoRad'):
                continue
            if flags.verbose:
                print(f'Accumulating {sys_label} ({var}) ...')
            # In reco mode use mc_weights only (unit unfolded weights),
            # matching plot_part_observable's `if flags.reco: sys_weights = np.ones_like(...)`
            sys_weight_key = None if flags.reco else f'weights{iter_step_string}'
            res = accumulate_histograms(
                sfiles, var, binning, [('weights', sys_weight_key)],
                eec_mode=eec_mode, include_E_wgt=False, verbose=flags.verbose,
            )
            sys_raw[sys_label] = res['weights']

    # Reco data raw counts (for stat uncertainty)
    data_raw_counts = None
    if flags.reco and not flags.blind and 'data' in batch_files:
        if flags.verbose:
            print(f'Accumulating data counts ({var}) ...')
        n_bins = len(binning) - 1
        data_raw_counts = np.zeros(n_bins)
        for fpath in batch_files['data']:
            with h5.File(fpath, 'r') as fh5:
                n_events = fh5['jet_pt'].shape[0]
                if flags.verbose:
                    print(f'  {os.path.basename(fpath)}  ({n_events} events)')
                if eec_mode:
                    eec_b = fh5['eec'][:]
                    valid = eec_b != -100
                    data_raw_counts += np.histogram(eec_b[valid], bins=binning)[0]
                else:
                    vals = fh5[var][:]
                    valid = get_valid_mask(fh5, var, vals)
                    data_raw_counts += np.histogram(vals[valid], bins=binning)[0]

    # Bootstrap (weights1..weightsN stored inside the same Rapgap batch files)
    boot_raw = None
    if flags.bootstrap:
        if flags.verbose:
            print(f'Accumulating bootstrap ({var}) ...')
        boot_raw = accumulate_bootstrap_histograms(
            rapgap_files, var, binning, flags.nboot, iter_step_string,
            eec_mode=eec_mode, include_E_wgt=False, verbose=flags.verbose,
        )

    # ------------------------------------------------------------------
    # Density-normalise for systematics
    # ------------------------------------------------------------------
    # In reco mode, nominal uses mc_weights only (no unfolded reweighting)
    nominal         = to_density(rapgap_sys['mc'] if flags.reco else rapgap_sys['weights'], binning)
    nominal_closure = to_density(djangoh_sys['mc'], binning)

    # ------------------------------------------------------------------
    # Systematic uncertainty -- EXACT same formula as plot_part_observable
    # ------------------------------------------------------------------
    total_unc = None
    sys_unc = None
    data_stat_unc = np.zeros(len(binning) - 1)
    sys_deviations = {}  # signed relative deviation of each source, for the breakdown plot

    if flags.sys:
        total_unc = np.zeros(len(binning) - 1)

        all_sources = list(batch_files.keys())
        for sys_label in all_sources:
            if flags.reco and sys_label in ('Rapgap', 'Djangoh', 'data'):
                continue

            if sys_label == 'Rapgap':
                sys_hist = to_density(
                    rapgap_sys['mc'] if flags.reco else rapgap_sys['closure'],
                    binning
                )
                ref_hist = nominal_closure

            elif sys_label == 'Djangoh':
                sys_hist = to_density(djangoh_sys['weights'], binning)
                ref_hist = nominal

            elif sys_label in sys_raw:
                sys_hist = to_density(sys_raw[sys_label], binning)
                ref_hist = nominal

            else:
                continue

            deviation = np.ma.divide(sys_hist, ref_hist).filled(1) - 1
            unc = deviation ** 2
            total_unc += unc
            print_label = 'non-closure' if sys_label == 'Rapgap' else sys_label
            sys_deviations[print_label] = deviation
            print(f'{var} {print_label}: max uncertainty = {np.max(np.sqrt(unc)):.4f}')

        sys_unc = np.sqrt(total_unc)
        # Statistical uncertainties
        if flags.reco:
            unc = 1.0 / (1e-9 + data_raw_counts)
            total_unc += unc
            data_stat_unc = np.sqrt(unc)
            print(f'{var} stat: max uncertainty = {np.max(data_stat_unc):.4f}')
        else:
            if flags.bootstrap and boot_raw is not None:
                print('Running over bootstrap entries')
                valid_boots = [
                    boot_raw[i - 1]
                    for i in range(1, flags.nboot)
                    if np.any(boot_raw[i - 1] > 0)
                ]
                if valid_boots:
                    boot_densities = np.array(
                        [to_density(b, binning) for b in valid_boots]
                    )
                    stat_unc = np.ma.divide(
                        np.std(boot_densities, axis=0),
                        np.mean(boot_densities, axis=0),
                    ).filled(0)
                    data_stat_unc = stat_unc
                    total_unc += stat_unc ** 2
                    print(f'{var} bootstrap: max uncertainty = {np.max(stat_unc):.4f}')

        total_unc = np.sqrt(total_unc)

    # Gen-level Rapgap without QED radiation (NoRad), for the QED corrections and/or plotting
    # TODO: EEC QED corrections need to be implemented differently, so they're skipped for now
    apply_QED = flags.QEDcorrections and not flags.reco and not flags.blind and not eec_mode
    plot_NoRad = flags.plot_NoRad and not flags.reco and not eec_mode
    if apply_QED or plot_NoRad:
        if flags.verbose:
            print(f'Accumulating NoRad ({var}) ...')
        norad = accumulate_histograms(
            batch_files['NoRad'], var, binning, [('mc', None)], verbose=flags.verbose,
        )

    # Binned QED corrections, applied to the unfolded data only:
    # shape without QED radiation (NoRad) / shape of nominal Rapgap (with QED radiation), at gen level
    if apply_QED:
        QED_corrections = np.ma.divide(
            to_density(norad['mc'], binning), to_density(rapgap_plot['mc'], binning)
        ).filled(1)
        rapgap_plot['unfolded'] = rapgap_plot['unfolded'] * QED_corrections

        print(f'{var} QED corrections:')
        for low, high, correction in zip(binning[:-1], binning[1:], QED_corrections):
            print(f'  [{low:.3g}, {high:.3g}): {correction:.4f}')

        fig, ax = utils.ScatterRoutine(
            {'RAPGAP Binned QED': (bin_centers, QED_corrections)},
            xlabel=info.name, ylabel='QED correction value',
        )
        ax.set_ylim(0.8, 1.4)
        # Setting log scale. Auto pick lower edge if log axis would start at 0
        if info.logx:
            ax.set_xscale('log')
        ax.set_xlim(binning[0] if binning[0] > 0 or not info.logx else None, binning[-1])
        ax.axhline(1.0, color='gray', linestyle='--')
        os.makedirs(flags.plot_folder, exist_ok=True)
        fig.savefig(os.path.join(flags.plot_folder, f'{version}_{flags.period}_{var}_QEDcorrections.pdf'))

    feed_dict = {
        data_name: bin_centers,
        'Rapgap':  bin_centers,
        'Djangoh': bin_centers,
    }
    weights_dict = {
        data_name: rapgap_plot['unfolded'],
        'Rapgap':  rapgap_plot['mc'],
        'Djangoh': djangoh_plot['mc'],
    }
    if plot_NoRad:
        feed_dict['Rapgap_NoRad'] = bin_centers
        weights_dict['Rapgap_NoRad'] = norad['mc']

    if flags.pythia is not None:
        pythia_result = load_pythia_histogram(flags.pythia, var, binning)
        if pythia_result is not None:
            feed_dict['Pythia']    = pythia_result[0]
            weights_dict['Pythia'] = pythia_result[1]
        elif flags.verbose:
            print(f'  Pythia: variable "{var}" not found in {flags.pythia}')

    if flags.reco and data_raw_counts is not None:
        data_density = to_density(data_raw_counts, binning)
        feed_dict['data']    = bin_centers
        weights_dict['data'] = data_density * bin_widths

    y_name = info.name.replace('[GeV]', r'[$\mathrm{GeV}^{-1}$]').replace('[rad]', r'[$\mathrm{rad}^{-1}$]')
    ylabel = (
        r'1/N $\mathrm{dN}/\mathrm{d}$%s' % y_name
        if flags.reco
        else r'$1/\sigma$ $\mathrm{d}\sigma/\mathrm{d}$%s' % y_name
    )

    if flags.blind:
        ratio_label = 'Ratio to Djangoh' if flags.reco else 'Model / Unfolded'
    else:
        ratio_label = 'Model / Data'

    hist_routine = utils.HistRoutinePart if eec_mode else utils.HistRoutine
    fig, ax = hist_routine(
        feed_dict,
        xlabel=info.name,
        ylabel=ylabel,
        weights=weights_dict,
        logy=info.logy,
        logx=info.logx,
        binning=binning,
        reference_name='Djangoh' if flags.blind and flags.reco else ('data' if flags.reco else data_name),
        label_loc='upper left',
        uncertainty=sys_unc,
        stat_uncertainty=data_stat_unc,
        show_stat_points=not flags.blind,
        **({} if eec_mode else {
            'show_top_band': not flags.blind,
            'ratio_label': ratio_label,
            'show_points': not flags.blind and not flags.reco,
        }),
    )

    ax.set_ylim(info.ylow, info.yhigh)

    if flags.period.startswith('Eplus'):
        beam_label = '$e^+$'
    elif flags.period.startswith('Eminus'):
        beam_label = '$e^-$'
    else:
        beam_label = flags.period
    ax.text(0.97, 0.97, beam_label, transform=ax.transAxes,
            ha='right', va='top', fontsize=20)

    os.makedirs(flags.plot_folder, exist_ok=True)
    if flags.blind:
        plot_tag = 'closure_reco' if flags.reco else 'closure'
    elif flags.reco:
        plot_tag = 'reco'
    else:
        plot_tag = 'unfolded'
    fig.savefig(os.path.join(flags.plot_folder, f'{version}_{flags.period}_{var}_{plot_tag}{iter_step_string}.pdf'))
    plt.close(fig)

    if flags.sys:
        fig = plot_sys_breakdown(info, binning, sys_deviations, total_unc, data_stat_unc, flags.niter, flags.step)
        fig.savefig(os.path.join(
            flags.plot_folder, f'{version}_{flags.period}_{var}_{plot_tag}_sys_breakdown{iter_step_string}.pdf'
        ))
        plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    flags = parse_arguments()
    opt = utils.LoadJson(flags.config)

    batch_files = get_batch_files(
        data_folder=flags.data_folder,
        period=flags.period,
        batch_tag=flags.batch_tag,
        suffix=flags.suffix,
        use_sys=flags.sys,
        reco=flags.reco,
        data_suffix=flags.data_suffix,
        bootstrap=flags.bootstrap,
        QED_corrections=flags.QEDcorrections or flags.plot_NoRad,
    )

    for label, files in batch_files.items():
        if not files:
            print(f'WARNING: no batch files found for {label}, skipping')
        else:
            print(f'{label}: {len(files)} file(s)')
            for f in files:
                print(f'  {os.path.basename(f)}')

    # The chosen iteration/step must be in the batch files, otherwise
    # the MC-only distribution would be plotted as unfolded
    if batch_files['Rapgap']:
        iter_step_string = f'_iter{flags.niter}_step{flags.step}'
        weight_key = f'closure_weights{iter_step_string}' if flags.blind else f'weights{iter_step_string}'
        with h5.File(batch_files['Rapgap'][0], 'r') as fh5:
            keys = list(fh5.keys())
        if weight_key not in keys:
            available = sorted(k for k in keys if 'weights_iter' in k)
            raise KeyError(
                f'{weight_key} not in {os.path.basename(batch_files["Rapgap"][0])}. '
                f'Check --niter/--step/--batch_tag. Available: {available}'
            )
        # Bootstrap weights only exist at the iterations given to --boot_niter
        if flags.bootstrap and f'weights1{iter_step_string}' not in keys:
            boot_iters = sorted({k.split('_iter')[1] for k in keys if k.startswith('weights1_iter')})
            raise KeyError(
                f'No bootstrap weights for iteration {flags.niter} step {flags.step} in '
                f'{os.path.basename(batch_files["Rapgap"][0])}. Bootstrap iterations available: {boot_iters}'
            )

    version = opt['NAME']

    # Plot the Centauro observables only if every set of batch files contains them
    plot_vars = list(var_names)
    first_files = [files[0] for files in batch_files.values() if files]
    if first_files:
        available = None
        for fpath in first_files:
            with h5.File(fpath, 'r') as fh5:
                keys = set(fh5.keys())
            available = keys if available is None else available & keys
        missing = [v for v in centauro_var_names if v not in available]
        if missing:
            print(f'Centauro observables not in batch files, skipping: {missing}')
        plot_vars += [v for v in centauro_var_names if v in available]

    for var in plot_vars:
        if 'weight' in var:
            continue
        plot_observable(flags, var, batch_files, version)


if __name__ == '__main__':
    main()
