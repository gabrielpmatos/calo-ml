#!/bin/bash

STARTDIR=$PWD
ALP_MASS=$1
SEED=$2
OUTFILE=$3

G4_SIM_DIR="/data/gpmatos/calo_sim/calo-ml/g4-atlas-calorimeter"
ENV_SCRIPT="${G4_SIM_DIR}/setupCVMFS.sh"
EXECUTABLE="${G4_SIM_DIR}/build/CaloR"

# Set up the environment
source $ENV_SCRIPT

# Run
$EXECUTABLE -a $ALP_MASS \
        -m $STARTDIR/macro.in \
        -s $SEED \
        -t 8

# Move file so condor can transfer
mv CaloResponce.root $STARTDIR/$OUTFILE.root

