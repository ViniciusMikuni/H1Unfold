# H1 OmniFold

## Contributing

### Linting
To lint the code, run:

```bash
ruff format .
ruff check --fix .
```

## Packages

You can run the code using the docker container with instructions written below or use the NERSC tensorflow module.

### Using the module and installing additional packages

Besides the tensorflow module, we only require a few additional packages that you can install with pip after loading the module. You can use the commands:

```bash
module load tensorflow
pip install uproot awkward fastjet==3.4.3.1
```

### Preparing new datasets
Convert the root files from the H1 analysis code to HDF5, then preprocess them. For multiprocessing, get a CPU node:

```bash
salloc -C cpu -q interactive -t 60 -N 1 -A m3246 --cpus-per-task=N
module load tensorflow
cd scripts
python prepare_data.py --sample DjangohEp --data-input INPUT/LOCATION --data-output OUTPUT/LOCATION [--num_processes N]
python preprocess.py --file_name Djangoh_Eplus0607 --data_folder OUTPUT/LOCATION [--num_processes N]
```

`prepare_and_preprocess.sh` runs both steps.


### Using shifter on Perlmutter
All the libraries required to run the code in the repo can be acessed through the docker image ```vmikuni/tensorflow:ngc-23.12-tf2-v1```. You can test it locally by doing:
```bash
shifter --image=vmikuni/tensorflow:ngc-23.12-tf2-v1 --module=gpu,nccl-2.18
```

The image does not include `fastjet` or `vector`. Install them once into your user site-packages from inside the image.
```bash
shifter --image=vmikuni/tensorflow:ngc-23.12-tf2-v1 --module=none pip install --user fastjet==3.4.3.1 vector
```

You can also submit jobs to slurm using the same shifter image. For an interactive session you can do:
```bash
salloc -C gpu -q interactive  -t 10 -n 16 --ntasks-per-node=4 --gpus-per-task=1  -A m3246 --gpu-bind=none  --image vmikuni/tensorflow:ngc-23.12-tf2-v1 --module=gpu,nccl-2.15
```

For an example for a job submission file, look at ```submit.sh``` in the scripts folder.


## Training

### Data splits for training and evaluation
So that pretraining, training, and evaluation use independent events, the simulated samples are split between them. The split is set with `SPLITS` in `JSON/config_general.json`, where each entry is the starting event followed by the number of events. For instance, `'Rapgap':{'pretrain':[0, 10000000], 'train':[10000000, 12500000], 'eval':[22500000, -1]}` uses 10M Rapgap events starting at event 0 for pretraining, 12.5M events starting at event 10M for training, and the remaining events (denoted with -1) starting at event 22.5M for evaluation. Djangoh, used as pseudo-data for pretraining and the closure test, has its own splits. Real H1 data is never split. Changing `SPLITS` requires retraining.

`evaluate.py` still assigns a weight to every event in the file. `save_unfolded_weights.py` only processes the `eval` split, and `--nmax` caps the number of events taken from it.

### Model Pre-Training

You can create the pretrained model using the following commands after creating the datasets:

```bash
python train.py --pretrain
```

Use the config files under the JSON folder ```config_general.json``` and ```config_omnifold.json``` to determine the baseline parameters of the training.

### Unfolding

Right now the closure test, standard unfolding and bootstrapping are available. Additional systematic uncertainties will be made available later as the respective files are processed. To train OmniFold you can run

```bash
python train.py [--closure] [--nstrap N] [--dataset ep/em]
```

### Evaluating the unfolding results

`evaluate.py` loads the trained models and computes the unfolded weights for every event of an MC file. One run can evaluate several iterations and steps, and all the weights go into one output file, which is a copy of `<sample>_prep.h5` with the weights added, named `<sample>_unfolded_<tag>.h5`. The tag lists the evaluated iterations and steps, e.g. `iter0to8_step1-2`, or `iter0-4-7_step2` when the iterations are not consecutive.

For the full files, use 16 GPUs:
```bash
salloc -C gpu -q interactive -t 240 -n 16 --ntasks-per-node=4 --gpus-per-task=1 -A m3246 --gpu-bind=none --image vmikuni/tensorflow:ngc-23.12-tf2-v1 --module=gpu,nccl-2.18
srun --mpi=pmi2 shifter python evaluate.py \
    --load_pretrain \
    --file Rapgap \
    --niter 0 1 2 3 4 5 6 7 8 \
    --step 1 2 \
    --data_folder /path/to/h5 \
    --weights /path/to/weights
```

The output file contains these weight datasets:

| Dataset | Content |
|---|---|
| `unfolded_weights_iter{i}_step{s}` | Nominal unfolding |
| `unfolded_weights_closure_iter{i}_step{s}` | Closure model (nominal Rapgap file only) |
| `unfolded_weights_boots{b}_iter{i}_step2` | Bootstrap replica `b` (with `--bootstrap`) |

- Step 1 (the reco-level reweighting) is only evaluated at iteration 0, with weight 1 for events that fail reco, so `--step 1` requires 0 in `--niter`.
- Each rank evaluates its events in chunks of `--chunk_size` so the full file fits in memory. A full Rapgap file with all of its iterations (35M events, iterations 0-8, steps 1 and 2) takes 1-2 hours on 16 GPUs.

### Saving unfolded weights to batch files

`save_unfolded_weights.py` reads an `evaluate.py` output file, clusters jets, computes the observables, and writes the results to per-batch HDF5 files. Only the `eval` split of the MC files is processed.

Every requested iteration and step is stored in each batch file, so the jets are clustered only once. The output files are named
```
<base>_unfolded_<tag>[_reco][_boot]_batch<NNNN>.h5
```
where `<tag>` comes from `--niter` and `--step` in the same way as for `evaluate.py`, e.g. `iter4to8_step2`. Data and NoRad files don't go through `evaluate.py`, so their batch files have no `_unfolded_<tag>`. Instead they look like `data_<period>[_reco]_batch<NNNN>.h5` and `Rapgap_<period>_NoRad[_reco]_batch<NNNN>.h5`.

Each batch file contains:
- the observables `jet_pt`, `jet_breit_pt`, `deltaphi`, `jet_tau10`, `zjet`, `zjet_breit`, plus `zjet_centauro`, `jet_centauro_pt`, `jet_centauro_E` and `Delta_zjet` with `--centauro`
- `mc_weights` (MC only)
- for each requested iteration `i` and step `s`: `weights_iter{i}_step{s}`, and `closure_weights_iter{i}_step{s}` for the nominal Rapgap file
- `weights{b}_iter{i}_step2` for bootstrap replica `b` at the `--boot_niter` iterations (with `--bootstrap`)

The script only needs CPUs. One CPU node with 32 ranks and batches of 210k events takes about 10-15 minutes per MC sample:
```bash
salloc -C cpu -q interactive -t 240 -N 1 -A m3246 --image vmikuni/tensorflow:ngc-23.12-tf2-v1
srun -n 32 --mpi=pmi2 shifter --module=none python save_unfolded_weights.py \
    --file Rapgap_Eplus0607_unfolded_iter0to8_step1-2.h5 \
    --data_folder /path/to/h5 \
    --output_folder /path/to/batches \
    --niter 4 5 6 7 8 \
    --step 2 \
    --batch_size 210000 \
    --centauro
```
For data, pass the prep file and `--reco`: `--file data_Eplus0607_prep.h5 --reco`.

For the QED corrections, pass the NoRad prep file without `--reco`: `--file Rapgap_Eplus0607_NoRad_prep.h5`. NoRad isn't used in training, so the whole file is processed instead of the `eval` split. Add `--centauro` if the other batch files have the Centauro observables.

## Including Centauro in analysis
To include Centauro in the jet clustering and plotting, you need to install a separate fastjet installation that has fjcontrib. `install_fastjet_contrib.sh` does this automatically. This should be run from outside the shifter container.

Once installed, `save_unfolded_weights.py` can calculate the Centauro observables with the `--centauro` flag. The path to the fastjet config file is set with `--fastjet_config_path` (by default it follows the default path in `install_fastjet_contrib.sh`).

## Plotting from batch files

`plot_from_batches.py` is a memory-efficient alternative to `plot.py`. Instead of loading all events at once, it iterates over the batch HDF5 files produced by `save_unfolded_weights.py` and accumulates weighted histograms for each observable. Centauro observables are plotted if they're contained in the .h5 files.

Each run plots one iteration and step, chosen with `--niter` and `--step` from batch files whose tag is given with `--batch_tag`. The script runs as a single process and only reads the batch files one at a time, so it can run on a login node:

```bash
shifter --image=vmikuni/tensorflow:ngc-23.12-tf2-v1 --module=none python plot_from_batches.py \
    --data_folder /path/to/batches \
    --plot_folder /path/to/plots \
    --batch_tag iter4to8_step2 \
    --niter 4 \
    --step 2 \
    [--sys] [--blind] [--reco] [--bootstrap --nboot 50] [--QEDcorrections] [--plot_NoRad]
```

Plots are saved as PDFs named `<version>_<period>_<var>_<tag>_iter<N>_step<S>.pdf` where `tag` is `unfolded`, `reco`, or `closure`.

`--QEDcorrections` applies binned QED corrections to the unfolded data. The correction in each bin is the normalized gen-level distribution of Rapgap without QED radiation (NoRad) divided by that of the nominal Rapgap. The values are printed and plotted in `<version>_<period>_<var>_QEDcorrections.pdf`. `--plot_NoRad` adds the NoRad distribution to the plots. Both need the NoRad batch files in `--data_folder` and are skipped in `--reco` mode and for the EEC observables. The corrections are also not applied with `--blind`.
