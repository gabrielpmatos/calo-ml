#!/bin/bash

# Get master version of ATLAS sim from git. 
# Good reason to keep master up to date and clean!
git clone -b master https://github.com/gabrielpmatos/g4-atlas-calorimeter.git
STARTDIR=$PWD
SEED=$1
OUTFILE=$2

# Compile G4 ATLAS simulation
cd g4-atlas-calorimeter
source setupCVMFS.sh
mkdir build
cd build
cmake ../ATLAS-simplified
make

# Run
./CaloR -m $STARTDIR/macro.in \
        -s $SEED

# Move file so condor can transfer
mv CaloResponce.root $STARTDIR/$OUTFILE.root

