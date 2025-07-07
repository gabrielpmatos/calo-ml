# Machine learning for photon jets

The trainings take as input a set of HDF5 files split into train/validation/test sets, which can be produced directly from the [simplified calorimeter](https://github.com/gabrielpmatos/g4-atlas-calorimeter/tree/master) simulation ROOT files using the `h5_process.py` and `train_test_val.py` scripts in the `analysis` folder of this repo. Though, the latest HDF5 files can also be found on the Nevis, UChicago, and LXPLUS machines, with a downloadable option available in [CERNBox](https://cernbox.cern.ch/s/whLcmr6fkezsPTj).

```
# Nevis
/nevis/katya01/data/users/gpm2117/calo_sim/calo-ml/samples/hdf5

# UChicago Tier3
/data/gpmatos/calo_sim/calo-ml/samples/hdf5s

# LXPLUS
/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s
```

The latest files have a symlink to `calo_ml_LATEST_<ALL/TRAIN/TEST/VAL>.hdf5`.

## Environments

Training the machine learning models requires an environment set up with XGBoost, PyTorch, and Tensorflow. The transformer, in addition to these, also requires PyTorch Lightning and SALT. We recommend using a conda environment to set up the `photon-jets` environment, for which a sample `.yaml` file with all dependencies can be found in the [top level](https://gitlab.cern.ch/lepton-jets/calo-ml/-/blob/master/environment.yml) of this repo. To create the environment from this file, you can run (assuming you have conda installed):

```
conda env create -p /path/to/envs/photon-jets -f environment.yml
```

To install a working version of SALT, go to the top level of this directory and run

```
git submodule init
git submodule update
``` 
to clone our [fork](https://gitlab.cern.ch/lepton-jets/salt) of the SALT code with the `photon-jets-gnn` branch. Then to install after creating and activating the conda environment, do: 

```
cd analysis/salt
python -m pip install -e .
```

> `NOTE:`
> You must use the `photon-jets-gnn` branch for the training with SALT to work. We've made some slight modifications for how the pre-processing in SALT works to accommodate the cell-level input of our dataset, so please make sure to use our fork, the right branch, and to `pip install` as above! The `.gitmodules` file makes it so the commands above will check out the correct branch.

If you plan to run the trainings in any of the machines listed above, you can also find these environments already installed at

```
# Nevis
/nevis/katya01/data/users/mbressan/.conda/envs/photon-jets

# UChicago Tier3
/data/mbressan/.conda/envs/photon-jets

# LXPLUS
/eos/user/m/mbressan/.conda/envs/photon-jets
```

You can create a symlink/alias in your own conda environments with 

```
conda create --name photon-jets-shared --clone /path/to/public/conda/envs/photon-jets
```

## Architectures

### BDT
WIP

### DNN on shower shapes
WIP

### DNN on calorimeter cells
WIP

### PFN
[Particle Flow Networks (PFNs)](https://arxiv.org/abs/1810.05165) are a specialized neural network architecture designed for analyzing collider events where the data consists of unordered, variable length sets of particles. 

Our PFN is defined in `model.py` and can be trained with `pfn_train.py` which requires inputting the train and val files and also accepts hyperparameter values as inputs. The `submit.sub` script will submit runs defined by the user in `args.txt` to the UChicago cluster and is useful when doing a hyperparameter scan. 

`analysis.py` contains functions to analyze the performance of various trained models:
  - Define which models to analyze in the variable `models`.
  - `process_models` saves all the model predictions to a single hdf5 file.
  - `overlay_roc_curves` and `overlay_training_curves` will overlay the results for all models that pass the `filter` requirements given to the function.

### Transformer
The transformer is implemented using the [SALT](https://ftag-salt.docs.cern.ch/) framework. SALT takes in a configuration `.yaml` file which describes the neural networks' modules and dimensions. There are many examples of these configuration files in the SALT [git repo](https://gitlab.cern.ch/atlas-flavor-tagging-tools/algorithms/salt/), and a top level description of the flavor-tagging GN1/GN2 architectures in this [PUB Note](https://cds.cern.ch/record/2811135/files/ATL-PHYS-PUB-2022-027.pdf).

SALT takes in as input the train/test/val split HDF5 files, as well as two yaml files:
1. `norm_dict.yaml`: calculates the mean and standard deviation of every feature in the train split HDF5 to perform a standard scaling on the fly.
2. `class_dict.yaml`: describes the relative weight of classes in the dataset

>>> 
`TIP:` For the `class_dict.yaml` the example below implies "class 1" has double the weight in the loss function than "class 0". This would be a scenario if, for example, you had twice as many background statistics than signal statistics and you wanted an unbiased training between signal and background.
```
jets:
  truth_label:
  - 1.0
  - 2.0
```
>>>

The `class_dict.yaml` and `norm_dict.yaml` are also provided in [CERNBox](https://cernbox.cern.ch/s/whLcmr6fkezsPTj) with the latest versions tagged as such.

For the training, you should provide your architecture structure as well as paths to the `.h5`/`.yaml` files in the SALT configuration file. For the transformer architecture, these can be found under the `gnn/configs` folder here. The optimal version of the model is still WIP, but the latest implementation is `photon_jets_gnn_optimal.yaml`. 

To train the model using SALT, you should run:
```
salt fit --config <path/to/config/file> --force
```

and to test/evaluate over a dataset, run:
```
salt test --config logs/<your_training>/config.yaml --data.test_file <path/to/HDF5>
```

You can monitor the status of your training by using the [comet](https://www.comet.com/) framework. Instructions for how to set it up can be found [here](https://ftag-salt.docs.cern.ch/setup/#comet).

For additional examples, please check out the SALT tutorials ([main tutorial](https://ftag-salt.docs.cern.ch/tutorial/), [Xbb tutorial](https://ftag-salt.docs.cern.ch/tutorial-Xbb/)).

In the `gnn` folder there are scripts for the full analysis workflow:
- The `photon_jets_gnn_template.jinja.yaml` template can be used to easily create config files for training the transformer. In `helpers.py`, use the function `write_configs` to create a config file from a dictionary of hyperparameters defined within the function.
- The submit script `submit.sub` along with `args.txt` are used to submit batch training to the UChicago cluster.
- To run a hyperparameter scan using optuna, use the scripts in the `optuna` folder:
  - `optuna_study.py` runs an optuna study with n trials
  - `optuna_submit.sub` will submit optuna trials from `optuna_run.sh` to the UChicago cluster.
  - `optuna_results.py` will print out the best trial and its val_loss and hyperparameters of a given optuna database.
- Once a set of architectures are trained, `analysis.sh` will make the full set of analysis plots:
  1. Define the `configs` variable as the list of configs to run over.
  2. `python helpers.py -t` plots training metrics (loss/acc vs epoch).
  3. `python helpers.py -s` will create a bash script that will run `salt fit` over all of your configs. Then you can `source run_salt_test.sh`
  4. `python helpers.py -p` plots the classifyer score, ROC curve, and significance.
