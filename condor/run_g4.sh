#!/bin/bash

# Get master version of ATLAS sim from git. 
# Good reason to keep master up to date and clean!
#git clone -b 6-smear-direction-of-particle-gun https://github.com/gabrielpmatos/g4-atlas-calorimeter.git
STARTDIR=$PWD
ALP_MASS=$1
SEED=$2
OUTFILE=$3

G4_SIM_DIR="/data/gpmatos/calo_sim/calo-ml/g4-atlas-calorimeter"
ENV_SCRIPT="${G4_SIM_DIR}/setupCVMFS.sh"
EXECUTABLE="${G4_SIM_DIR}/build/CaloR"

# Compile G4 ATLAS simulation
#cd g4-atlas-calorimeter
#source setupCVMFS.sh
#mkdir build
#cd build
#cmake ../ATLAS-simplified
#make

source $ENV_SCRIPT

# Run
$EXECUTABLE -a $ALP_MASS \
        -m $STARTDIR/macro.in \
        -s $SEED \
        -t 8

# Move file so condor can transfer
mv CaloResponce.root $STARTDIR/$OUTFILE.root

