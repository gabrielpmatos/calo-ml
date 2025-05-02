## Condor submit scripts to generate events with the ATLAS simplified calorimeter.

### Compiling the ATLAS simplified calorimeter code
To use these scripts, you should first have a version of the [ATLAS simplified calorimeter](https://github.com/gabrielpmatos/g4-atlas-calorimeter/tree/master) repo checked out and compiled. Note that the compilation requires a CentOS7 machine, so you first need to set up a container with

```
# For UChicago
setupATLAS -c centos7 -m /data

# For LXPLUS
setupATLAS -c centos7
```

and then follow these instructions to compile

```
source setupCVMFS.sh
mkdir build
cd build
cmake ../ATLAS-simplified/
make -j8
```

### Submitting jobs to condor
The main submit script is `submit_condor.py` which takes in the following arguments:

```
options:
  -h, --help            show this help message and exit
  -n N_EVENTS, --n_events N_EVENTS
                        Total number of events to generate.
  -p PARTICLE, --particle PARTICLE
                        Particle to shoot from particle gun.
  -a ALP_MASS, --alp_mass ALP_MASS
                        ALP mass to generate (in GeV). [!DEPRECATED]
  -e ENERGY, --energy ENERGY
                        Particle energy to generate from particle gun (in GeV). [!DEPRECATED]
  -s SEED, --seed SEED  Random seed for the jobs.
  -o OUT_PREFIX, --out_prefix OUT_PREFIX
                        Output file prefix.
```

The number of events to batch by are determined by `NEVENTS_PER_BATCH` in the python script and is set to a default of 1k. The user can then pick the source particle to shoot with the particle gun from the following options:

```
particles: ["e-", "e+", "gamma", "pi0", "Zd", "ALP"]
```

The latest version of the Geant4 code generates particles with energies uniformly distributed between 50 - 300 GeV. In the particular case for ALPs, they are generated with masses also uniformly distributed between 0.05 GeV - 2.5 GeV (this makes some options such as the `ALP_MASS` and `ENERGY` above deprecated). Another thing to keep in mind is that the latest version of the code uses 8 threads in the simulation, so you have to request at least 8 CPUs for your job (or change the G4 sim code accordingly).

### Example condor submit
Here's an example that will generate 250k single-photon events

```
python submit_condor.py -n 250000 -p gamma -s 42 -o gamma_test
```

The output files will be `gamma_test_seed_<seed_number>_idx_<batch_index>.root`. One can then hadd the output files to make a merged version.

