import numpy as np

import os
import h5py as h5
import fnmatch
import re

from concurrent.futures import ProcessPoolExecutor
from merge_h5 import merge_h5_files
import uproot3 as uproot


def log(*args, data_file=None, **kwargs):
    """Flushed print, prefixed with the data file's name when given, so lines from parallel workers can be told apart."""
    kwargs.setdefault("flush", True)
    if data_file is not None:
        args = (f"{os.path.basename(data_file)}:", *args)
    print(*args, **kwargs)


# File numbers to always skip. Applies to the nominal files and to every sys variation.
EXCLUDED_FILES = {
    "RapgapEp": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    "DjangohEp": [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
    ],
    "RapgapEm": [1, 2, 3, 4, 5, 6, 7],
    "DjangohEm": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
}


def convert_to_np(
    file_list,
    base_path,
    name,
    is_data=False,
    max_part=191,  # Overall maximum
    max_nonzero=132,  # Maximum number after applying the per-particle selection
    nevts=30000000,
    gen_only=False,
):
    reco_dict = {
        "event_features": [],
        "particle_features": [],
    }
    gen_dict = {
        "event_features": [],
        "particle_features": [],
    }
    var_list = ["Q2", "y", "e_px", "e_py", "e_pz", "wgt"]
    mask_list = [
        "y",
        "ptmiss",
        "Empz",
    ]  # Variables used only to determine the selection but not used during unfolding
    particle_list = ["part_pt", "part_eta", "part_phi", "part_charge"]

    for ifile, f in enumerate(file_list):
        try:
            # print("evaluating file {}".format(f))
            tmp_file = uproot.open(os.path.join(base_path, f))[
                "{}/minitree".format(name)
            ]
            # print("loaded file")
        except Exception as e:
            log(f"Error loading file: {e}", data_file=f)
            continue

        reco_dict["event_features"].append(
            np.stack([tmp_file[feat].array()[:nevts] for feat in var_list], -1)
        )
        reco_dict["particle_features"].append(
            np.stack(
                [
                    tmp_file[feat].array()[:nevts].pad(max_part).fillna(0).regular()
                    for feat in particle_list
                ],
                -1,
            )
        )
        mask_reco = np.stack([tmp_file[feat].array()[:nevts] for feat in mask_list], -1)
        if "Data" not in name:
            gen_dict["event_features"].append(
                np.stack(
                    [
                        tmp_file["gen_" + feat].array()[:nevts]
                        for feat in var_list
                        if "wgt" not in feat
                    ],
                    -1,
                )
            )
            mask_gen = tmp_file["gen_y"].array()[:nevts]
            # Keep only Q2>100 GeV^2

            mask_evt = gen_dict["event_features"][ifile][:, 0] > 100
            reco_dict["particle_features"][ifile] = reco_dict["particle_features"][
                ifile
            ][mask_evt]
            reco_dict["event_features"][ifile] = reco_dict["event_features"][ifile][
                mask_evt
            ]

            gen_dict["particle_features"].append(
                np.stack(
                    [
                        tmp_file["gen_" + feat]
                        .array()[:nevts]
                        .pad(max_part)
                        .fillna(0)
                        .regular()
                        for feat in particle_list
                    ],
                    -1,
                )
            )

            # Set charge to 0 for gen particles outside the tracker acceptance
            gen_dict["particle_features"][-1][:, :, -1] *= (
                np.abs(gen_dict["particle_features"][-1][:, :, 1]) < 2.0
            )

            # print("Removing events")
            # Remove events not passing Q2> 100
            gen_dict["particle_features"][ifile] = gen_dict["particle_features"][ifile][
                mask_evt
            ]
            gen_dict["event_features"][ifile] = gen_dict["event_features"][ifile][
                mask_evt
            ]
            mask_reco = mask_reco[mask_evt]
            mask_gen = mask_gen[mask_evt]

            log(
                "Rejecting {} from gen Q2>100 cut".format(
                    1.0 - 1.0 * np.sum(mask_evt) / mask_evt.shape[0]
                ),
                data_file=f,
            )

        log("Number of events: {}".format(mask_reco.shape[0]), data_file=f)
        # 0.08 < y < 0.7, ptmiss < 10, 45 < empz < 65 and Q2 > 150
        pass_reco = (
            (mask_reco[:, 0] > 0.08)
            & (mask_reco[:, 0] < 0.7)
            & (mask_reco[:, 1] < 10.0)
            & (mask_reco[:, 2] > 45.0)
            & (mask_reco[:, 2] < 65)
            & (reco_dict["event_features"][ifile][:, 0] > 150)
        )

        # Particle dataset

        # part pT > 0.1 GeV, -1.5 < part eta < 2.75
        mask_part = (
            (reco_dict["particle_features"][ifile][:, :, 0] > 0.1)
            & (reco_dict["particle_features"][ifile][:, :, 1] > -1.5)
            & (reco_dict["particle_features"][ifile][:, :, 1] < 2.75)
        )
        reco_dict["particle_features"][ifile] = (
            reco_dict["particle_features"][ifile] * mask_part[:, :, None]
        )
        if not gen_only:
            nonempty_event_mask = (
                np.sum(reco_dict["particle_features"][ifile][:, :, 0], 1) > 0
            )
            log(
                "Fraction of reco events that are empty: {}".format(
                    np.sum(~nonempty_event_mask) / nonempty_event_mask.shape[0]
                ),
                data_file=f,
            )
            pass_reco = (pass_reco) & (nonempty_event_mask)
            del nonempty_event_mask

        reco_dict["event_features"][ifile] = np.concatenate(
            (reco_dict["event_features"][ifile], pass_reco[:, None]), -1
        )
        del mask_reco, pass_reco

        del mask_part
        if "Data" not in name:
            log("Adding Gen info", data_file=f)

            # 0.2 < y < 0.7 and Q2 > 150
            pass_gen = (
                (mask_gen > 0.2)
                & (mask_gen < 0.7)
                & (gen_dict["event_features"][ifile][:, 0] > 150)
            )

            # part pT > 0.1 GeV, -1.5 < part eta < 2.75

            mask_part = (
                (gen_dict["particle_features"][ifile][:, :, 0] > 0.1)
                & (gen_dict["particle_features"][ifile][:, :, 1] > -1.5)
                & (gen_dict["particle_features"][ifile][:, :, 1] < 2.75)
            )
            gen_dict["particle_features"][ifile] = (
                gen_dict["particle_features"][ifile] * mask_part[:, :, None]
            )

            # Reject events in case there's no particle left
            nonempty_event_mask_gen = (
                np.sum(gen_dict["particle_features"][ifile][:, :, 0], 1) > 0
            )
            pass_gen = (pass_gen) & (nonempty_event_mask_gen)
            gen_dict["event_features"][ifile] = np.concatenate(
                (gen_dict["event_features"][ifile], pass_gen[:, None]), -1
            )

            del mask_gen, pass_gen, nonempty_event_mask_gen

        # Quantifying our reco and gen cuts
        pass_reco = reco_dict["event_features"][ifile][:, -1] == 1
        log(
            "Fraction passing pass_reco: {}".format(
                np.sum(pass_reco) / pass_reco.shape[0]
            ),
            data_file=f,
        )
        if "Data" not in name:
            pass_gen = gen_dict["event_features"][ifile][:, -1] == 1
            log(
                "Fraction passing pass_gen: {}".format(
                    np.sum(pass_gen) / pass_gen.shape[0]
                ),
                data_file=f,
            )
            log(
                "Fraction passing reco and passing gen: {}".format(
                    np.sum((pass_reco) & (pass_gen)) / pass_reco.shape[0]
                ),
                data_file=f,
            )
            log(
                "Fraction failing reco but passing gen: {}".format(
                    np.sum((~pass_reco) & (pass_gen)) / pass_reco.shape[0]
                ),
                data_file=f,
            )
            log(
                "Fraction within fiducial region that fail reco: {}".format(
                    np.sum((~pass_reco) & (pass_gen)) / np.sum(pass_gen)
                ),
                data_file=f,
            )
            log(
                "Fraction failing gen but passing reco: {}".format(
                    np.sum((pass_reco) & (~pass_gen)) / pass_reco.shape[0]
                ),
                data_file=f,
            )
            log(
                "Fraction failing both pass_reco and pass_gen: {}".format(
                    np.sum((~pass_reco) & (~pass_gen)) / pass_reco.shape[0]
                ),
                data_file=f,
            )
            del pass_gen
        del pass_reco

    # Name for messages after the loop. convert_to_np is called with one file at a time
    data_file = file_list[0] if len(file_list) == 1 else None

    if len(reco_dict["event_features"]) == 0:
        # None of the files could be loaded
        return None, None

    reco_dict["event_features"] = np.concatenate(reco_dict["event_features"])
    reco_dict["particle_features"] = np.concatenate(reco_dict["particle_features"])

    # Make sure reco particles that do not pass reco cuts are indeed zero padded
    reco_dict["particle_features"] *= reco_dict["event_features"][:, -1, None, None]
    order = np.argsort(-reco_dict["particle_features"][:, :, 0], 1)
    reco_dict["particle_features"] = np.take_along_axis(
        reco_dict["particle_features"], order[:, :, None], 1
    )
    max_nonzero_reco = np.max(np.sum(reco_dict["particle_features"][:, :, 0] > 0, 1))
    reco_dict["particle_features"] = reco_dict["particle_features"][:, :max_nonzero]

    log("Maximum reco particle multiplicity", max_nonzero_reco, data_file=data_file)
    if "Data" not in name:
        gen_dict["event_features"] = np.concatenate(gen_dict["event_features"])
        gen_dict["particle_features"] = np.concatenate(gen_dict["particle_features"])

        order = np.argsort(-gen_dict["particle_features"][:, :, 0], 1)
        gen_dict["particle_features"] = np.take_along_axis(
            gen_dict["particle_features"], order[:, :, None], 1
        )
        max_nonzero_gen = np.max(np.sum(gen_dict["particle_features"][:, :, 0] > 0, 1))
        gen_dict["particle_features"] = gen_dict["particle_features"][:, :max_nonzero]

        log("Maximum gen particle multiplicity", max_nonzero_gen, data_file=data_file)
    del tmp_file
    return reco_dict, gen_dict


FILE_NUMBER_RE = re.compile(r"_(\d+)\.(?:nominal|sys_\d+)\.root$")


def find_files_with_string(directory, string, exclude=()):
    exclude = set(exclude)
    matching_files = []
    for filename in os.listdir(directory):
        if not fnmatch.fnmatch(filename, string):
            continue
        m = FILE_NUMBER_RE.search(filename)
        if m and int(m.group(1)) in exclude:
            continue
        matching_files.append(filename)
    if exclude:
        log(
            f"Excluding file numbers {sorted(exclude)}; {len(matching_files)} files kept"
        )
    return matching_files


def get_file_number(file):
    # Used to sort the files. Files without a number (e.g. Data_Eplus0607.root) go first
    m = FILE_NUMBER_RE.search(file)
    return int(m.group(1)) if m else -1


def convert_and_write_one_file(
    i, file, base_path, name, data_output, output_prefix, gen_only=False
):
    log("Loading file", data_file=file)
    reco, gen = convert_to_np([file], base_path, name=name, gen_only=gen_only)
    if reco is None:
        log("Skipped: could not be loaded", data_file=file)
        return None

    # Grabbing the number from the input root file so we can use that in the output file name
    m = FILE_NUMBER_RE.search(file)
    file_number = m.group(1) if m else i
    output_file = os.path.join(data_output, f"{output_prefix}_{file_number}.h5")
    with h5.File(output_file, "w") as fh5:
        fh5.create_dataset("reco_particle_features", data=reco["particle_features"])
        fh5.create_dataset("reco_event_features", data=reco["event_features"])
        if "Data" not in name:
            fh5.create_dataset("gen_particle_features", data=gen["particle_features"])
            fh5.create_dataset("gen_event_features", data=gen["event_features"])

    log(
        f"Finished: {len(reco['event_features'])} events -> {output_file}",
        data_file=file,
    )
    return output_file


def process_files(
    file_list,
    base_path,
    name,
    data_output,
    output_prefix,
    combine,
    keep_intermediate,
    gen_only=False,
    num_processes=1,
):
    # Convert each root file to its own h5 file, then optionally merge them into <output_prefix>.h5
    if len(file_list) == 0:
        raise Exception("ERROR: No files found")

    # Sort by file number, the same order preprocess.py uses
    file_list = sorted(file_list, key=get_file_number)
    # Convert num_processes files at a time. The results come back in the same order as file_list
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = [
            executor.submit(
                convert_and_write_one_file,
                i,
                file,
                base_path,
                name,
                data_output,
                output_prefix,
                gen_only=gen_only,
            )
            for i, file in enumerate(file_list)
        ]
        output_files = [f.result() for f in futures]
    # Files that could not be loaded return None
    output_files = [f for f in output_files if f is not None]

    if combine:
        merge_h5_files(
            input_files=output_files,
            output_file=os.path.join(data_output, f"{output_prefix}.h5"),
            is_mc="Data" not in name,
            delete_inputs=not keep_intermediate,
        )


def create_toy(data_output):
    nevts = 1000000
    nfeat = 4
    npart = 100

    mean1 = 1.0
    std1 = 1.0
    mean2 = 0.8
    std2 = 1.0

    std_smear = 0.1

    def create_gen(nevts, nfeat, npart, mean, std):
        evt = np.random.normal(
            size=(nevts, nfeat),
            loc=mean * np.ones((nevts, nfeat)),
            scale=std * np.ones((nevts, nfeat)),
        )
        part = np.random.normal(
            size=(nevts, npart, nfeat),
            loc=mean * np.ones((nevts, npart, nfeat)),
            scale=std * np.ones((nevts, npart, nfeat)),
        )
        return evt, part

    gen1_evt, gen1_part = create_gen(nevts, nfeat, npart, mean1, std1)
    gen2_evt, gen2_part = create_gen(nevts, nfeat, npart, mean2, std2)

    def smear(sample, std):
        return std * np.random.normal(size=sample.shape) + sample

    reco1_evt = smear(gen1_evt, std_smear)
    reco1_part = smear(gen1_part, std_smear)

    reco2_evt = smear(gen2_evt, std_smear)
    reco2_part = smear(gen2_part, std_smear)

    # Add mock weights and pass reco flags
    pass_reco1 = np.random.randint(2, size=(nevts, 1))
    reco1_evt *= pass_reco1
    pass_reco2 = np.random.randint(2, size=(nevts, 1))
    reco2_evt *= pass_reco2
    weights = np.ones((nevts, 1))
    reco1_evt = np.concatenate((reco1_evt, weights, pass_reco1), -1)
    reco2_evt = np.concatenate((reco2_evt, weights, pass_reco2), -1)
    gen1_evt = np.concatenate((gen1_evt, weights), -1)
    gen2_evt = np.concatenate((gen2_evt, weights), -1)

    with h5.File(os.path.join(data_output, "toy1.h5"), "w") as fh5:
        fh5.create_dataset("reco_particle_features", data=reco1_part)
        fh5.create_dataset("reco_event_features", data=reco1_evt)
        fh5.create_dataset("gen_particle_features", data=gen1_part)
        fh5.create_dataset("gen_event_features", data=gen1_evt)

    with h5.File(os.path.join(data_output, "toy2.h5"), "w") as fh5:
        fh5.create_dataset("reco_particle_features", data=reco2_part)
        fh5.create_dataset("reco_event_features", data=reco2_evt)
        fh5.create_dataset("gen_particle_features", data=gen2_part)
        fh5.create_dataset("gen_event_features", data=gen2_evt)


if __name__ == "__main__":
    import argparse

    # Convert root files to h5 inputs that are easier to load when training OmniFold

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-input",
        default="/global/cfs/cdirs/m3246/H1/root/",
        help="Folder containing data and MC files in the root format",
    )
    parser.add_argument(
        "--data-output",
        default="/global/cfs/cdirs/m3246/H1/h5",
        help="Output folder containing data and MC files",
    )

    parser.add_argument(
        "--sample",
        default="dataEp",
        help="Sample to process. Options are: dataEp, dataEm, RapgapEp, RapgapEm, DjangohEp, DjangohEm, "
        "the systematic variations of the MC samples with _sys0, _sys1, _sys5, _sys7 or _sys11 "
        "(e.g. RapgapEp_sys0), RapgapEp_NoRad, DjangohEp_NoRad and RapgapEm_NoRad",
    )
    parser.add_argument(
        "--no-combine",
        dest="combine",
        action="store_false",
        help="Do not merge the per-file h5 outputs into a single h5 file at the end",
    )
    parser.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Keep the per-file h5 outputs. Without this they are deleted as they are merged",
    )
    parser.add_argument(
        "--num_processes",
        type=int,
        default=1,
        help="Number of files to process in parallel",
    )
    flags = parser.parse_args()
    excluded = EXCLUDED_FILES.get(flags.sample.split("_sys")[0], [])
    if not flags.combine and not flags.keep_intermediate:
        raise Exception(
            "ERROR: --no-combine without --keep-intermediate would not save any output"
        )
    os.makedirs(flags.data_output, exist_ok=True)

    # create_toy(flags.data_output)

    if flags.sample == "dataEp":
        log("Processing Data")
        file_list = [
            "out_ep0607/Data_Eplus0607_0.nominal.root",
            "out_ep0607/Data_Eplus0607_1.nominal.root",
            "out_ep0607/Data_Eplus0607_2.nominal.root",
            "out_ep0607/Data_Eplus0607_3.nominal.root",
        ]
        process_files(
            file_list,
            flags.data_input,
            name="Data",
            data_output=flags.data_output,
            output_prefix="data_Eplus0607",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "dataEm":
        log("Processing Data")
        file_list = [
            "out_em06/Data_Eminus06_0.nominal.root",
            "out_em06/Data_Eminus06_1.nominal.root",
        ]
        process_files(
            file_list,
            flags.data_input,
            name="Data",
            data_output=flags.data_output,
            output_prefix="data_Eminus06",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "RapgapEp":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/out_ep0607",
            "Rapgap_Eplus0607_*.root",
            exclude=excluded,
        )
        # file_list = ["/global/cfs/cdirs/m3246/vmikuni/H1v2/root/out_ep0607/Rapgap_Eplus0607_4.nominal.root"]
        process_files(
            file_list,
            flags.data_input + "/out_ep0607",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eplus0607",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )
    elif flags.sample == "DjangohEp":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/out_ep0607",
            "Django_Eplus0607_*.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/out_ep0607",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eplus0607",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "DjangohEm":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/out_em06", "Django_Eminus06_*.root", exclude=excluded
        )
        process_files(
            file_list,
            flags.data_input + "/out_em06",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eminus06",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "RapgapEm":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/out_em06", "Rapgap_Eminus06_*.root", exclude=excluded
        )
        ###file_list = ['Rapgap_Eminus06_122.nominal.root'] #quick testing
        process_files(
            file_list,
            flags.data_input + "/out_em06",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eminus06",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "RapgapEp_sys0":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_ep0607",
            "Rapgap_Eplus0607_*sys_0.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_ep0607",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eplus0607_sys0",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "RapgapEp_sys1":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_ep0607_corrected_sys1_sys5",
            "Rapgap_Eplus0607_*sys_1.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_ep0607_corrected_sys1_sys5",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eplus0607_sys1",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "RapgapEp_sys5":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_ep0607_corrected_sys1_sys5",
            "Rapgap_Eplus0607_*sys_5.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_ep0607_corrected_sys1_sys5",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eplus0607_sys5",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )
    elif flags.sample == "RapgapEp_sys7":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_ep0607",
            "Rapgap_Eplus0607_*sys_7.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_ep0607",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eplus0607_sys7",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )
    elif flags.sample == "RapgapEp_sys11":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_ep0607",
            "Rapgap_Eplus0607_*sys_11.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_ep0607",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eplus0607_sys11",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "DjangohEp_sys0":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_ep0607",
            "Django_Eplus0607_*sys_0.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_ep0607",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eplus0607_sys0",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "DjangohEp_sys1":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_ep0607",
            "Django_Eplus0607_*sys_1.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_ep0607",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eplus0607_sys1",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "DjangohEp_sys5":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_ep0607",
            "Django_Eplus0607_*sys_5.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_ep0607",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eplus0607_sys5",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )
    elif flags.sample == "DjangohEp_sys7":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_ep0607",
            "Django_Eplus0607_*sys_7.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_ep0607",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eplus0607_sys7",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )
    elif flags.sample == "DjangohEp_sys11":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_ep0607",
            "Django_Eplus0607_*sys_11.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_ep0607",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eplus0607_sys11",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "RapgapEm_sys0":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_em06",
            "Rapgap_Eminus06_*sys_0.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_em06",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eminus06_sys0",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "RapgapEm_sys1":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_em06_corrected_sys1_sys5",
            "Rapgap_Eminus06_*sys_1.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_em06_corrected_sys1_sys5",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eminus06_sys1",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "RapgapEm_sys5":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_em06_corrected_sys1_sys5",
            "Rapgap_Eminus06_*sys_5.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_em06_corrected_sys1_sys5",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eminus06_sys5",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )
    elif flags.sample == "RapgapEm_sys7":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_em06",
            "Rapgap_Eminus06_*sys_7.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_em06",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eminus06_sys7",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )
    elif flags.sample == "RapgapEm_sys11":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_em06",
            "Rapgap_Eminus06_*sys_11.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_em06",
            name="Rapgap",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eminus06_sys11",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "DjangohEm_sys0":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_em06",
            "Django_Eminus06_*sys_0.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_em06",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eminus06_sys0",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "DjangohEm_sys1":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_em06",
            "Django_Eminus06_*sys_1.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_em06",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eminus06_sys1",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "DjangohEm_sys5":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_em06",
            "Django_Eminus06_*sys_5.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_em06",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eminus06_sys5",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )
    elif flags.sample == "DjangohEm_sys7":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_em06",
            "Django_Eminus06_*sys_7.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_em06",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eminus06_sys7",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )
    elif flags.sample == "DjangohEm_sys11":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/sys/out_em06",
            "Django_Eminus06_*sys_11.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/sys/out_em06",
            name="Django",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eminus06_sys11",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
        )

    elif flags.sample == "RapgapEp_NoRad":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/out_ep_norad",
            "RaNorad_Eplus0607*.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/out_ep_norad",
            name="RaNorad",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eplus0607_NoRad",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
            gen_only=True,
        )

    elif flags.sample == "DjangohEp_NoRad":
        log("Processing Djangoh")
        file_list = find_files_with_string(
            flags.data_input + "/out_ep_norad",
            "DjNorad_Eplus0607*.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/out_ep_norad",
            name="DjNorad",
            data_output=flags.data_output,
            output_prefix="Djangoh_Eplus0607_NoRad",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
            gen_only=True,
        )

    elif flags.sample == "RapgapEm_NoRad":
        log("Processing Rapgap")
        file_list = find_files_with_string(
            flags.data_input + "/out_em_norad",
            "RaNorad_Eminus06*.root",
            exclude=excluded,
        )
        process_files(
            file_list,
            flags.data_input + "/out_em_norad",
            name="RaNorad",
            data_output=flags.data_output,
            output_prefix="Rapgap_Eminus06_NoRad",
            combine=flags.combine,
            keep_intermediate=flags.keep_intermediate,
            num_processes=flags.num_processes,
            gen_only=True,
        )

    else:
        raise Exception("ERROR: Sample not recognized")
