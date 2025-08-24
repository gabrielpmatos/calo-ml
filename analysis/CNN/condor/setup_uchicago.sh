#!/bin/bash
# Setup script for CNN CONDOR system on UChicago cluster
# Based on CNN Development notes and existing setup patterns

set -e  # Exit on error

echo "CNN CONDOR Setup for UChicago Cluster"
echo "====================================="

# Configuration
UCHICAGO_USER="azamer"
UCHICAGO_HOST="login.af.uchicago.edu"
LXPLUS_USER="azamer"
LXPLUS_HOST="lxplus-gpu.cern.ch"
REMOTE_BASE_DIR="/data/azamer"
LOCAL_BASE_DIR="/eos/user/a/azamer"

# Check if running on lxplus
if [[ $(hostname) == *"lxplus"* ]]; then
    echo "Running on lxplus - will transfer to UChicago"
    TRANSFER_MODE="from_lxplus"
elif [[ $(hostname) == *"kicp"* ]]; then
    echo "Running on UChicago - will sync from lxplus"
    TRANSFER_MODE="to_uchicago"
else
    echo "Unknown host - please run on lxplus or UChicago cluster"
    exit 1
fi

# Function to transfer data
transfer_data() {
    echo "Step 1: Transferring preprocessed data..."

    if [[ $TRANSFER_MODE == "from_lxplus" ]]; then
        # Transfer FROM lxplus TO uchicago
        echo "Syncing preprocessed data to UChicago..."
        rsync -avz --progress \
            $LOCAL_BASE_DIR/data/ALP_HDF5/rawCords/preprocessed/ \
            $UCHICAGO_USER@$UCHICAGO_HOST:$REMOTE_BASE_DIR/ALP_HDF5/rawCords/preprocessed/

        rsync -avz --progress \
            $LOCAL_BASE_DIR/data/ALP_HDF5/rawCords3D/preprocessed/ \
            $UCHICAGO_USER@$UCHICAGO_HOST:$REMOTE_BASE_DIR/ALP_HDF5/rawCords3D/preprocessed/

    elif [[ $TRANSFER_MODE == "to_uchicago" ]]; then
        # Pull FROM lxplus TO uchicago (running on uchicago)
        echo "Pulling preprocessed data from lxplus..."
        rsync -avz --progress \
            $LXPLUS_USER@$LXPLUS_HOST:$LOCAL_BASE_DIR/data/ALP_HDF5/rawCords/preprocessed/ \
            $REMOTE_BASE_DIR/ALP_HDF5/rawCords/preprocessed/

        rsync -avz --progress \
            $LXPLUS_USER@$LXPLUS_HOST:$LOCAL_BASE_DIR/data/ALP_HDF5/rawCords3D/preprocessed/ \
            $REMOTE_BASE_DIR/ALP_HDF5/rawCords3D/preprocessed/
    fi

    echo "Data transfer completed!"
}

# Function to setup environment
setup_environment() {
    echo "Step 2: Setting up conda environment..."

    if [[ $TRANSFER_MODE == "to_uchicago" ]]; then
        # Create conda environment on UChicago
        if ! conda env list | grep -q "lepton-jets"; then
            echo "Creating lepton-jets conda environment..."
            conda create -n lepton-jets python=3.10 -y
            conda activate lepton-jets

            # Install PyTorch with CUDA
            conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

            # Install ML libraries
            pip install spconv-cu118 pandas numpy scikit-learn matplotlib seaborn tqdm pyyaml h5py

            echo "Conda environment created successfully!"
        else
            echo "Environment lepton-jets already exists"
        fi

        # Set up environment variables
        echo "Setting up environment variables..."
        echo "export ALP_DATA_PATH=$REMOTE_BASE_DIR/ALP_HDF5" >> ~/.bashrc
        echo "Environment variables added to ~/.bashrc"
    fi
}

# Function to transfer code
transfer_code() {
    echo "Step 3: Transferring code repository..."

    if [[ $TRANSFER_MODE == "from_lxplus" ]]; then
        # Transfer code from lxplus
        rsync -avz --progress --exclude='*.pyc' --exclude='__pycache__' \
            /eos/user/a/azamer/calo-ml/analysis/CNN/ \
            $UCHICAGO_USER@$UCHICAGO_HOST:$REMOTE_BASE_DIR/calo-ml/analysis/CNN/

    elif [[ $TRANSFER_MODE == "to_uchicago" ]]; then
        # Pull code from lxplus
        mkdir -p $REMOTE_BASE_DIR/calo-ml/analysis/
        rsync -avz --progress --exclude='*.pyc' --exclude='__pycache__' \
            $LXPLUS_USER@$LXPLUS_HOST:/eos/user/a/azamer/calo-ml/analysis/CNN/ \
            $REMOTE_BASE_DIR/calo-ml/analysis/CNN/
    fi

    echo "Code transfer completed!"
}

# Function to verify setup
verify_setup() {
    echo "Step 4: Verifying setup..."

    if [[ $TRANSFER_MODE == "to_uchicago" ]]; then
        # Check data exists
        if [[ -d "$REMOTE_BASE_DIR/ALP_HDF5/rawCords/preprocessed" ]]; then
            echo "✓ 2D SpConv data found"
            ls -la $REMOTE_BASE_DIR/ALP_HDF5/rawCords/preprocessed/ | head -3
        else
            echo "✗ 2D SpConv data missing"
        fi

        if [[ -d "$REMOTE_BASE_DIR/ALP_HDF5/rawCords3D/preprocessed" ]]; then
            echo "✓ 3D SpConv data found"
            ls -la $REMOTE_BASE_DIR/ALP_HDF5/rawCords3D/preprocessed/ | head -3
        else
            echo "✗ 3D SpConv data missing"
        fi

        # Check code
        if [[ -f "$REMOTE_BASE_DIR/calo-ml/analysis/CNN/cnn_train.py" ]]; then
            echo "✓ Training code found"
        else
            echo "✗ Training code missing"
        fi

        # Test conda environment
        source activate lepton-jets
        if python -c "import torch; import spconv; print('✓ PyTorch and SpConv working')"; then
            echo "✓ Environment setup successful"
        else
            echo "✗ Environment issues detected"
        fi
    fi

    echo "Verification completed!"
}

# Main execution
main() {
    echo "Transfer mode: $TRANSFER_MODE"
    echo "Host: $(hostname)"
    echo "User: $(whoami)"
    echo ""

    read -p "Proceed with setup? [y/N]: " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        transfer_data
        setup_environment
        transfer_code
        verify_setup

        echo ""
        echo "Setup completed successfully!"
        echo ""
        echo "Next steps:"
        echo "1. Test the setup:"
        echo "   cd $REMOTE_BASE_DIR/calo-ml/analysis/CNN"
        echo "   python condor/submit_cnn_sweep.py --dry-run"
        echo ""
        echo "2. Submit test jobs:"
        echo "   python condor/submit_cnn_sweep.py --max-jobs 2"
        echo ""
        echo "3. Monitor progress:"
        echo "   python condor/monitor_jobs.py"
    else
        echo "Setup cancelled"
    fi
}

# Run main function
main
