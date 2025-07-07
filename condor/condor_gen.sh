#!/bin/bash

# Condor arguments
BATCHSIZE=$1
PARTICLE=$2
ENERGY=$3
ALP_MASS=$4
SEED=$5
OUTFILE=$6

# Setup environment so we can run setupATLAS
export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
export ALRB_localConfigDir=$HOME/localConfig

sed -i -e "s/\(beamOn \).*/\1${BATCHSIZE}/" macro.in
sed -i -e "s/\(particle \).*/\1${PARTICLE}/" macro.in
sed -i -e "s/\(energy \).*/\1${ENERGY} GeV/" macro.in

source ${ATLAS_LOCAL_ROOT_BASE}/user/atlasLocalSetup.sh -c centos7 -m /data -r "source run_g4.sh ${ALP_MASS} ${SEED} ${OUTFILE}"

