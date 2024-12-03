#!/bin/bash

# Get master version of ATLAS sim from git. 
# Good reason to keep master up to date and clean!
git clone -b master https://github.com/gabrielpmatos/g4-atlas-calorimeter.git
STARTDIR=$PWD
ALP_MASS=$1
SEED=$2
OUTFILE=$3

# Compile G4 ATLAS simulation
cd g4-atlas-calorimeter
source setupCVMFS.sh
mkdir build
cd build
cmake ../ATLAS-simplified
make

# Run
./CaloR -a $ALP_MASS \
        -m $STARTDIR/macro.in \
        -s $SEED

# Move file so condor can transfer
mv CaloResponce.root $STARTDIR/$OUTFILE.root

