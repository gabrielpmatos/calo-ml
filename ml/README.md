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
cd analysis/salt
git checkout photon-jets-gnn
``` 
to clone our [fork](https://gitlab.cern.ch/lepton-jets/salt) of the SALT code with the `photon-jets-gnn` branch. Then to install, in the `analysis/salt` directory after creating and activating the conda environment, do: 

```
python -m pip install -e .
```

> `NOTE:`
> You must use the `photon-jets-gnn` branch for the training with SALT to work. We've made some slight modifications for how the pre-processing in SALT works to accommodate the cell-level input of our dataset, so please make sure to use our fork, the right branch, and to `pip install` as above!

If you plan to run the trainings in any of the machines listed above, you can also find these environments already installed at

```
# Nevis
/nevis/katya01/data/users/mbressan/.conda/envs/photon-jets

# UChicago Tier3
TBD

# LXPLUS
TBD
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
WIP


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

For the training, you should provide your architecture structure as well as paths to the `.h5`/`.yaml` files in the SALT configuration file. For the transformer architecture, these can be found under the `gnn` folder here. The optimal version of the model is still WIP, but the latest implementation is `photon_jets_gnn_v5p1_with_regression.yaml`. 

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
