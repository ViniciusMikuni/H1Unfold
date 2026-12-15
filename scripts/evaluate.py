import argparse
import gc
import os
import numpy as np
import tensorflow as tf
from dataloader import Dataset
import utils
from omnifold import Multifold
import horovod.tensorflow as hvd
import h5py as h5

hvd.init()


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_folder",
        default="/global/cfs/cdirs/m3246/H1/h5/",
        help="Folder containing data and MC files",
    )
    # parser.add_argument('--data_folder', default='/global/cfs/cdirs/m3246/vmikuni/H1v2/h5/', help='Folder containing data and MC files')
    parser.add_argument(
        "--output_folder",
        default=None,
        help="Folder to save the file with the unfolded weights. Defaults to --data_folder",
    )
    parser.add_argument(
        "--weights",
        default="/global/cfs/cdirs/m3246/H1/weights/",
        help="Folder to store trained weights",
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
    parser.add_argument("--file", default="Rapgap", help="File to load")
    parser.add_argument(
        "--dataset",
        default="ep",
        help="Choice between ep or em datasets",
    )

    parser.add_argument(
        "--niter",
        type=int,
        nargs="+",
        default=[4],
        help="Omnifold iterations to evaluate",
    )
    parser.add_argument(
        "--step",
        type=int,
        nargs="+",
        choices=[1, 2],
        default=[2],
        help="Omnifold steps to evaluate. Step 1 is only evaluated at iteration 0",
    )

    parser.add_argument(
        "--nmax",
        type=int,
        default=-1,
        help="Number of rows (from row 0) to evaluate, -1 for the whole file",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=500_000,
        help="Rows each rank loads at a time. Peak memory is about 50 GB per million rows per rank",
    )

    parser.add_argument(
        "--bootstrap",
        action="store_true",
        default=False,
        help="Load models for bootstrapping",
    )
    parser.add_argument(
        "--nboot", type=int, default=100, help="Number of bootstrap models to load"
    )
    parser.add_argument(
        "--boot_niter",
        type=int,
        nargs="+",
        default=None,
        help="Omnifold iterations at which the bootstrap models are evaluated (step 2 only). "
        "Required with --bootstrap",
    )
    parser.add_argument(
        "--jobNum",
        type=int,
        default=-1,
        help="Evaluate the models trained with train.py --jobNum N",
    )
    parser.add_argument(
        "--closure_only",
        action="store_true",
        default=False,
        help="Only evaluate the closure model (e.g. before the model trained on data exists)",
    )
    parser.add_argument(
        "--verbose", action="store_true", default=False, help="Increase print level"
    )
    flags = parser.parse_args()
    if flags.closure_only:
        if flags.bootstrap:
            parser.error("--closure_only cannot be combined with --bootstrap")
        if "Rapgap" not in flags.file or "sys" in flags.file:
            parser.error("--closure_only only applies to the nominal Rapgap file")
    if 1 in flags.step and 0 not in flags.niter:
        parser.error("step 1 is only evaluated at iteration 0: add 0 to --niter")
    if flags.bootstrap and flags.boot_niter is None:
        parser.error(
            "--bootstrap needs --boot_niter: the iterations to evaluate the bootstrap models at"
        )

    return flags


def get_dataloaders(flags, file_name, nevents, batch_start, batch_end):
    """Load rows [batch_start, batch_end) of the file, all on this rank"""
    return {
        file_name: Dataset(
            [file_name],
            flags.data_folder,
            is_mc=True,
            rank=0,
            size=1,
            nmax=nevents,
            batch_start=batch_start,
            batch_end=batch_end,
            pass_fiducial=False,
            pass_reco=False,
        )
    }


def main():
    utils.setup_gpus(hvd.local_rank())
    flags = parse_arguments()
    opt = utils.LoadJson(flags.config)

    mc_file = utils.get_sample_name(flags.file, flags.dataset)
    assert "data" not in flags.file, "ERROR: Data does not need to be evaluated!"
    assert "NoRad" not in flags.file, "ERROR: NoRad does not need to be evaluated!"

    # Rows [0, nevents) are evaluated
    nevents = flags.nmax
    if nevents < 0:
        with h5.File(os.path.join(flags.data_folder, mc_file), "r") as fh5:
            nevents = fh5["reco_event_features"].shape[0]

    # Step 1 is only evaluated at iteration 0
    evals = [(i, s) for i in flags.niter for s in flags.step if s == 2 or i == 0]
    if 1 in flags.step and hvd.rank() == 0:
        print("Step 1 is only evaluated at iteration 0")

    # Every weight to evaluate: (dataset name, model, version, niter, step, bootstrap number)
    # One model per version, reused for every checkpoint and chunk
    jobs = []
    if not flags.closure_only:
        version = utils.get_version(mc_file, flags, opt)
        mfold = Multifold(version=version, verbose=hvd.rank() == 0)
        mfold.PrepareModel()
        for niter, step in evals:
            jobs.append(
                (
                    f"unfolded_weights_iter{niter}_step{step}",
                    mfold,
                    version,
                    niter,
                    step,
                    0,
                )
            )
        if flags.bootstrap:
            for niter in flags.boot_niter:
                for i in range(1, flags.nboot):
                    jobs.append(
                        (
                            f"unfolded_weights_boots{i}_iter{niter}_step2",
                            mfold,
                            version,
                            niter,
                            2,
                            i,
                        )
                    )
    if "Rapgap" in flags.file and "sys" not in flags.file:
        # Same name train.py/omnifold.py give the closure model
        closure_version = f"{opt['NAME']}_{flags.dataset}_closure"
        if flags.jobNum != -1:
            closure_version += f"_job{flags.jobNum}"
        if flags.load_pretrain:
            closure_version += "_pretrained"
        mfold_closure = Multifold(version=closure_version, verbose=hvd.rank() == 0)
        mfold_closure.PrepareModel()
        for niter, step in evals:
            jobs.append(
                (
                    f"unfolded_weights_closure_iter{niter}_step{step}",
                    mfold_closure,
                    closure_version,
                    niter,
                    step,
                    0,
                )
            )

    # Each rank evaluates its own block of consecutive rows, chunk_size rows at a time,
    # so the memory used does not grow with the number of events
    per_rank = (nevents + hvd.size() - 1) // hvd.size()
    rank_start = min(hvd.rank() * per_rank, nevents)
    rank_end = min(rank_start + per_rank, nevents)
    local_weights = {job[0]: [] for job in jobs}
    for chunk_start in range(rank_start, rank_end, flags.chunk_size):
        chunk_end = min(chunk_start + flags.chunk_size, rank_end)
        print(
            f"[rank {hvd.rank()}] evaluating rows [{chunk_start}, {chunk_end}) of [{rank_start}, {rank_end})",
            flush=True,
        )
        dataloaders = get_dataloaders(flags, mc_file, nevents, chunk_start, chunk_end)
        for w_name, model, version, niter, step, nboot in jobs:
            local_weights[w_name].append(
                utils.evaluate_model(
                    flags,
                    opt,
                    mc_file,
                    dataloaders,
                    niter=niter,
                    step=step,
                    version=version,
                    bootstrap=nboot > 0,
                    nboot=nboot,
                    mfold=model,
                    gather=False,
                )
            )
        del dataloaders
        gc.collect()

    # The rank blocks are in row order, so gathering them gives the weights of rows [0, nevents)
    weights = {}
    for w_name, chunks in local_weights.items():
        local = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        weights[w_name] = hvd.allgather(tf.constant(local)).numpy()

    if hvd.rank() == 0:
        print("Done with network evaluation, saving new files...")
        replace_string = f"unfolded_{utils.iter_step_tag(flags.niter, flags.step)}"
        if flags.jobNum != -1:
            replace_string = f"job{flags.jobNum}_{replace_string}"
        input_file_name = os.path.join(
            flags.data_folder, utils.get_sample_name(flags.file, flags.dataset)
        )
        output_folder = (
            flags.data_folder if flags.output_folder is None else flags.output_folder
        )
        os.makedirs(output_folder, exist_ok=True)
        output_file_name = os.path.join(
            output_folder,
            os.path.basename(input_file_name).replace("prep", replace_string),
        )

        with (
            h5.File(input_file_name, "r") as src_file,
            h5.File(output_file_name, "w") as dst_file,
        ):
            # Copy all previous content
            def visitor(name, node):
                if isinstance(node, h5.Dataset):
                    src_file.copy(name, dst_file, name)

            src_file.visititems(visitor)
            # save weights
            for w_name in weights:
                dst_file.create_dataset(w_name, data=weights[w_name])


if __name__ == "__main__":
    main()
