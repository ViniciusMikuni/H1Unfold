import numpy as np
import argparse
import os
import gc
from dataloader import Dataset
from utils import *
import horovod.tensorflow as hvd
from plot_utils import *
import h5py as h5

hvd.init()


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_folder",
        default="/pscratch/sd/v/vmikuni/H1v2/h5",
        help="Folder containing data and MC files",
    )
    parser.add_argument(
        "--output_folder",
        default="/pscratch/sd/t/twamorka/h1/batchfiles/",
        help="",
    )
    parser.add_argument(
        "--weights", default="../weights", help="Folder to store trained weights"
    )
    parser.add_argument(
        "--load_pretrain",
        action="store_true",
        default=False,
        help="Load pretrained model instead of starting from scratch",
    )
    parser.add_argument(
        "--config",
        default="config_general.json",
        help="Basic config file containing general options",
    )
    parser.add_argument(
        "--reco", action="store_true", default=False, help="Plot reco level results"
    )
    parser.add_argument(
        "--niter",
        type=int,
        nargs="+",
        default=[4],
        help="Omnifold iterations to load (as evaluated by evaluate.py)",
    )
    parser.add_argument(
        "--step",
        type=int,
        nargs="+",
        choices=[1, 2],
        default=[2],
        help="Omnifold steps to load. Step 1 only exists at iteration 0",
    )
    parser.add_argument(
        "--nmax",
        type=int,
        default=-1,
        help="Maximum number of events to load from the eval split (-1 for the full split)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=30_000, help="Batch size for processing"
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        default=False,
        help="Load models for bootstrapping",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Path to HDF5 file containing pre-evaluated weights",
    )
    parser.add_argument(
        "--nboot", type=int, default=50, help="Number of bootstrap models to load"
    )
    parser.add_argument(
        "--boot_niter",
        type=int,
        nargs="+",
        default=None,
        help="Omnifold iterations of the bootstrap weights to load (step 2 only, as evaluated by "
        "evaluate.py --boot_niter). Required with --bootstrap",
    )
    parser.add_argument(
        "--verbose", action="store_true", default=False, help="Increase print level"
    )
    parser.add_argument("--eec", action="store_true", default=False, help="Get EEC")
    parser.add_argument(
        "--centauro",
        action="store_true",
        default=False,
        help="Also cluster Breit-frame jets with Centauro and save the Centauro observables "
        "(zjet_centauro, jet_centauro_pt, jet_centauro_E, Delta_zjet)",
    )
    parser.add_argument(
        "--fastjet_config_path",
        type=str,
        default="../fastjet-3.4.3-install/bin/fastjet-config",
        help="Path to the fastjet-config of a fastjet install with fastjet-contrib (used with --centauro)",
    )
    parser.add_argument(
        "--require_reco",
        action="store_true",
        default=False,
        help="Gen-level observables, but keep only events passing BOTH pass_gen and pass_reco. "
        "Use a separate --output_folder, since file names are unchanged",
    )
    parser.add_argument(
        "--closure_only",
        action="store_true",
        default=False,
        help="Allow files without 'unfolded_weights' (closure-only evaluation, or a prep file "
        "such as Djangoh); only the closure weights and mc_weights are saved",
    )
    flags = parser.parse_args()
    if flags.require_reco and flags.reco:
        raise ValueError("--require_reco is for gen-level observables; do not combine with --reco")
    if flags.closure_only and flags.bootstrap:
        raise ValueError("--closure_only cannot be combined with --bootstrap")
    if 1 in flags.step and 0 not in flags.niter:
        parser.error("step 1 is only evaluated at iteration 0: add 0 to --niter")
    if flags.bootstrap and flags.boot_niter is None:
        parser.error("--bootstrap needs --boot_niter: the iterations of the bootstrap weights to load")

    return flags


def get_dataloaders_batch(
    flags, file_names, batch_start, batch_end, split_start, split_nevents
):
    """Load a batch window [batch_start, batch_end) entirely on this rank.
    The weights are normalized over the whole split [split_start, split_start + split_nevents)"""
    dataloaders = {}

    for name in file_names:
        if "data" in name:
            dataloaders[name] = Dataset(
                [name],
                flags.data_folder,
                is_mc=False,
                rank=0,
                size=1,
                split_start=split_start,
                nmax=split_nevents,
                batch_start=batch_start,
                batch_end=batch_end,
                pass_reco=True,
            )
        else:
            dataloaders[name] = Dataset(
                [name],
                flags.data_folder,
                is_mc=True,
                rank=0,
                size=1,
                split_start=split_start,
                nmax=split_nevents,
                batch_start=batch_start,
                batch_end=batch_end,
                pass_fiducial=not flags.reco,
                pass_reco=flags.reco or flags.require_reco,
                gen_only="NoRad" in name,
            )

    return dataloaders


def get_deltaphi(jet, elec):
    delta_phi = np.abs(np.pi + jet[:, :, 2] - elec[:, None, 4])
    delta_phi[delta_phi > 2 * np.pi] -= 2 * np.pi
    return delta_phi


def load_weights_slice(flags, global_start, global_end):
    """Load a slice of the weights of every requested iteration/step from the HDF5 file.
    Returns a dict keyed by the batch file dataset names:
    weights_iter{i}_step{s}, closure_weights_iter{i}_step{s}, weights{b}_iter{i}_step2"""
    weights = {}
    # Step 1 is only evaluated at iteration 0 (same as evaluate.py)
    evals = [(i, s) for i in flags.niter for s in flags.step if s == 2 or i == 0]

    if "data" not in flags.file:
        print(f"[rank {hvd.rank()}] load_weights_slice: opening weights file", flush=True)
        with h5.File(os.path.join(flags.data_folder, flags.file), "r") as fh5:
            total_size = fh5["reco_event_features"].shape[0]
            start = global_start
            end = min(global_end, total_size)

            print(f"[rank {hvd.rank()}] load_weights_slice: reading [{start}, {end})", flush=True)

            pass_gen = fh5["gen_event_features"][start:end, -1] == 1
            pass_reco = fh5["reco_event_features"][start:end, -1] == 1

            if flags.require_reco:
                combined_mask = pass_gen & pass_reco
            elif not flags.reco:
                combined_mask = pass_gen
            else:
                combined_mask = pass_reco

            for niter, step in evals:
                tag = f"_iter{niter}_step{step}"

                key = f"unfolded_weights{tag}"
                if key in fh5:
                    weights[f"weights{tag}"] = fh5[key][start:end][combined_mask]
                elif not flags.closure_only:
                    raise KeyError(
                        f"File has no dataset '{key}' "
                        "(check --niter/--step, or use --closure_only if only the closure model was evaluated)"
                    )

                key = f"unfolded_weights_closure{tag}"
                if key in fh5:
                    weights[f"closure_weights{tag}"] = fh5[key][start:end][combined_mask]

            # Bootstrap weights only exist at the --boot_niter iterations, step 2
            if flags.bootstrap and "Rapgap" in flags.file:
                for niter in flags.boot_niter:
                    tag = f"_iter{niter}_step2"
                    for i in range(1, flags.nboot):
                        key = f"unfolded_weights_boots{i}{tag}"
                        if key in fh5:
                            weights[f"weights{i}{tag}"] = fh5[key][start:end][combined_mask]
                        else:
                            print(f"[rank {hvd.rank()}] Warning: bootstrap key {key} not found, skipping")

        print(f"[rank {hvd.rank()}] load_weights_slice: done", flush=True)

    return weights


def process_batch(
    flags, batch_start, batch_end, weights_dict, opt, split_start, split_nevents
):
    """Load and process events in [batch_start, batch_end) split across ranks"""

    print(f"[rank {hvd.rank()}] process_batch: loading data [{batch_start}, {batch_end})", flush=True)

    mc_files = [flags.file]
    dataloaders = get_dataloaders_batch(
        flags, mc_files, batch_start, batch_end, split_start, split_nevents
    )

    print(f"[rank {hvd.rank()}] process_batch: undo_standardizing", flush=True)
    undo_standardizing(flags, dataloaders)
    print(f"[rank {hvd.rank()}] process_batch: cluster_jets", flush=True)
    cluster_jets(dataloaders, n_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    print(f"[rank {hvd.rank()}] process_batch: cluster_breit", flush=True)
    if flags.centauro:
        cluster_breit(
            flags,
            dataloaders,
            clustering_type="all",
        )
        print(f"[rank {hvd.rank()}] process_batch: calculate_Delta_zjet", flush=True)
        calculate_Delta_zjet(dataloaders)
    else:
        cluster_breit(flags, dataloaders, clustering_type="kt")

    del dataloaders[flags.file].part, dataloaders[flags.file].mask
    gc.collect()

    dataset = dataloaders[flags.file]

    print(f"[rank {hvd.rank()}] process_batch: extracting results ({dataset.all_jets.shape[0]} events)", flush=True)
    results = {
        'jet_pt': dataset.all_jets[:, :, 0],
        'jet_breit_pt': dataset.all_jets_breit[:, :, 0],
        'deltaphi': get_deltaphi(dataset.all_jets, dataset.event),
        'jet_tau10': dataset.all_jets[:, :, 4],
        'zjet': dataset.all_jets[:, :, 9],
        'zjet_breit': dataset.all_jets_breit[:, :, 7],
    }

    if flags.centauro:
        results['zjet_centauro'] = dataset.all_jets_breit_centauro[:, :, 7]
        results['jet_centauro_pt'] = dataset.all_jets_breit_centauro[:, :, 0]
        results['jet_centauro_E'] = dataset.all_jets_breit_centauro[:, :, 3]
        # Events without a kt or Centauro jet have NaN for Delta_zjet
        results['Delta_zjet'] = np.asarray(dataset.Delta_zjet, dtype=np.float64)

    if "data" not in flags.file:
        results['mc_weights'] = dataset.weight
        results['weights'] = weights_dict

    del dataloaders
    gc.collect()

    print(f"[rank {hvd.rank()}] process_batch: done", flush=True)
    return results




def main():
    utils.setup_gpus(hvd.local_rank())
    flags = parse_arguments()
    opt = utils.LoadJson(flags.config)

    # Eval split of this file from SPLITS in the config. Data and NoRad (not used in training) are not split
    # Rows [split_start, split_start + split_nevents) are processed, and the weights are normalized over them
    if "NoRad" in flags.file:
        split_start, split_nevents = 0, -1
    elif "Rapgap" in flags.file:
        split_start, split_nevents = opt["SPLITS"]["Rapgap"]["eval"]
    elif "Djangoh" in flags.file:
        split_start, split_nevents = opt["SPLITS"]["Djangoh"]["eval"]
    else:
        split_start, split_nevents = 0, -1
    if split_nevents == -1:  # up to the end of the file
        with h5.File(os.path.join(flags.data_folder, flags.file), "r") as fh5:
            split_nevents = fh5["reco_event_features"].shape[0] - split_start
    if flags.nmax > 0:  # --nmax caps the number of events, e.g. for quick tests
        split_nevents = min(split_nevents, flags.nmax)
    batch_size = flags.batch_size
    num_batches = (split_nevents + batch_size - 1) // batch_size

    print(f"[rank {hvd.rank()}] eval rows [{split_start}, {split_start + split_nevents}), num_batches={num_batches}, hvd.size()={hvd.size()}", flush=True)

    # Data and NoRad don't go through evaluate.py: they have no unfolded weights,
    # so their batch file names have no "_unfolded_<tag>"
    has_unfolded_weights = "data" not in flags.file and "NoRad" not in flags.file

    # Sample name from the input file name. The input is either
    #   an evaluate.py output:     Rapgap_Eplus0607_unfolded_iter0to8_step1-2.h5 -> Rapgap_Eplus0607
    #   or a prepare_data.py file: Rapgap_Eplus0607_NoRad_prep.h5 -> Rapgap_Eplus0607_NoRad
    file_name = os.path.splitext(flags.file)[0]   # drop .h5
    sample_name = file_name.split("_unfolded")[0]  # drop _unfolded_<tag> (evaluate.py output)
    sample_name = sample_name.removesuffix("_prep")  # drop _prep (prepare_data.py file)

    # Batch file names: <sample>[_unfolded_<tag>][_reco][_boot]_batch<NNNN>.h5
    # The tag lists the iterations/steps saved in this run (--niter/--step),
    # e.g. Rapgap_Eplus0607_unfolded_iter4to8_step2_batch0000.h5, data_Eplus0607_reco_batch0000.h5
    name_parts = [sample_name]
    if has_unfolded_weights:
        name_parts.append(f"unfolded_{utils.iter_step_tag(flags.niter, flags.step)}")
    if flags.reco:
        name_parts.append("reco")
    if flags.bootstrap and "Rapgap" in flags.file and has_unfolded_weights:
        name_parts.append("boot")
    batch_file_prefix = "_".join(name_parts)

    os.makedirs(flags.output_folder, exist_ok=True)

    if flags.centauro:
        compile_centauro(flags.fastjet_config_path)

    # Strided round-robin: rank r handles batches r, r+size, r+2*size, ...
    for batch_idx in range(hvd.rank(), num_batches, hvd.size()):
        batch_start = split_start + batch_idx * batch_size
        batch_end = min(batch_start + batch_size, split_start + split_nevents)

        print(f"[rank {hvd.rank()}] processing batch {batch_idx} events [{batch_start}, {batch_end})", flush=True)

        if has_unfolded_weights:
            weights_dict = load_weights_slice(flags, batch_start, batch_end)
        else:
            weights_dict = {}

        results = process_batch(
            flags, batch_start, batch_end, weights_dict, opt, split_start, split_nevents
        )

        output_file_name = f"{batch_file_prefix}_batch{batch_idx:04d}.h5"
        output_path = os.path.join(flags.output_folder, output_file_name)

        if os.path.exists(output_path):
            os.remove(output_path)

        with h5.File(output_path, 'w') as fh5:
            if 'mc_weights' in results:
                fh5.create_dataset("mc_weights", data=results['mc_weights'])

            if "data" not in flags.file and 'weights' in results:
                # weights_iter{i}_step{s}, closure_weights_iter{i}_step{s}, weights{b}_iter{i}_step2
                for w_name, w in results['weights'].items():
                    fh5.create_dataset(w_name, data=w)

            fh5.create_dataset("jet_pt", data=results['jet_pt'])
            fh5.create_dataset("jet_breit_pt", data=results['jet_breit_pt'])
            fh5.create_dataset("deltaphi", data=results['deltaphi'])
            fh5.create_dataset("jet_tau10", data=results['jet_tau10'])
            fh5.create_dataset("zjet", data=results['zjet'])
            fh5.create_dataset("zjet_breit", data=results['zjet_breit'])
            for var in ("zjet_centauro", "jet_centauro_pt", "jet_centauro_E", "Delta_zjet"):
                if var in results:
                    fh5.create_dataset(var, data=results[var])

        n_entries = results['jet_pt'].shape[0]
        print(f"[rank {hvd.rank()}] saved batch {batch_idx} to {output_file_name} ({n_entries:,} entries)", flush=True)
        del results, weights_dict
        gc.collect()
    

if __name__ == "__main__":
    main()