import argparse
import os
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
        "--nmax", type=int, default=-1, help="Maximum number of events to load"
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

    return flags


def get_dataloaders(flags, file_names):
    # Load the data from the simulations
    dataloaders = {}

    for name in file_names:
        dataloaders[name] = Dataset(
            [name],
            flags.data_folder,
            is_mc=True,
            rank=hvd.rank(),
            size=hvd.size(),
            nmax=None if flags.nmax < 0 else flags.nmax,
            pass_fiducial=False,
            pass_reco=False,
        )

    return dataloaders


def main():
    utils.setup_gpus(hvd.local_rank())
    flags = parse_arguments()
    opt = utils.LoadJson(flags.config)

    mc_files = [utils.get_sample_name(flags.file, flags.dataset)]

    if flags.verbose and hvd.rank() == 0:
        print(f"Will load the following files : {mc_files[0]}")

    dataloaders = get_dataloaders(flags, mc_files)

    assert "data" not in flags.file, "ERROR: Data does not need to be evaluated!"

    # Step 1 is only evaluated at iteration 0
    evals = [(i, s) for i in flags.niter for s in flags.step if s == 2 or i == 0]
    if 1 in flags.step and hvd.rank() == 0:
        print("Step 1 is only evaluated at iteration 0")

    weights = {}
    for dataset in dataloaders:
        if flags.verbose and hvd.rank() == 0:
            print(f"Evaluating weights for dataset {dataset}")

        # One model per version, reused for every checkpoint
        version = utils.get_version(dataset, flags, opt)
        mfold = Multifold(version=version, verbose=hvd.rank() == 0)
        mfold.PrepareModel()

        if flags.bootstrap:
            for niter in flags.niter:
                for i in range(1, flags.nboot):
                    if hvd.rank() == 0:
                        print(f"Evaluating boot {i}, iteration {niter}")
                    weights[f"unfolded_weights_boots{i}_iter{niter}_step2"] = (
                        utils.evaluate_model(
                            flags,
                            opt,
                            dataset,
                            dataloaders,
                            niter=niter,
                            step=2,
                            version=version,
                            bootstrap=True,
                            nboot=i,
                            mfold=mfold,
                        )
                    )

        if not flags.closure_only:
            for niter, step in evals:
                weights[f"unfolded_weights_iter{niter}_step{step}"] = (
                    utils.evaluate_model(
                        flags,
                        opt,
                        dataset,
                        dataloaders,
                        niter=niter,
                        step=step,
                        version=version,
                        mfold=mfold,
                    )
                )
        if "Rapgap" in flags.file and "sys" not in flags.file:
            # Same name train.py/omnifold.py give the closure model
            closure_version = f"{opt['NAME']}_{flags.dataset}_closure"
            if flags.load_pretrain:
                closure_version += "_pretrained"
            mfold_closure = Multifold(version=closure_version, verbose=hvd.rank() == 0)
            mfold_closure.PrepareModel()
            for niter, step in evals:
                weights[f"unfolded_weights_closure_iter{niter}_step{step}"] = (
                    utils.evaluate_model(
                        flags,
                        opt,
                        dataset,
                        dataloaders,
                        niter=niter,
                        step=step,
                        version=closure_version,
                        mfold=mfold_closure,
                    )
                )

    if hvd.rank() == 0:
        print("Done with network evaluation, saving new files...")
        replace_string = f"unfolded_{utils.iter_step_tag(flags.niter, flags.step)}"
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
