"""
Data loading utilities for CNN training.
Supports both regular datasets and SpConv datasets with flexible configuration.
"""

import torch
from torch.utils.data import DataLoader
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset
from spCNN.spConvDataset import SpConvDataset, get_dataloader


def create_datasets(args, main_path, mem_chunk=10):
    """
    Create train, validation, and test datasets based on model type and dataset configuration.

    Args:
        args: Parsed arguments containing model, dataset, and other parameters
        main_path: Base path to the data directory
        mem_chunk: Maximum chunks to keep in memory

    Returns:
        tuple: (train_dataset, val_dataset, test_dataset)
    """
    if args.model.startswith("SpConv_"):
        # Use SpConv dataset and loader
        spconv_path = main_path + "/" + args.dataset
        train_path = spconv_path + "/preprocessed/train_data_metadata_spconv.json"
        test_path = spconv_path + "/preprocessed/test_data_metadata_spconv.json"
        val_path = spconv_path + "/preprocessed/val_data_metadata_spconv.json"

        train_dataset = SpConvDataset(train_path, max_chunks_in_memory=mem_chunk)
        val_dataset = SpConvDataset(val_path, max_chunks_in_memory=mem_chunk)
        test_dataset = SpConvDataset(test_path, max_chunks_in_memory=mem_chunk)

        # Validate format compatibility
        is_3d_model = args.model == "SpConv_SS3L_3D"
        expected_format = "spconv_3d" if is_3d_model else "spconv_2d"
        # Accept both spconv_2d and spconv_2d_unbinned for 2D models
        if is_3d_model:
            if train_dataset.format_type != "spconv_3d":
                raise ValueError(
                    f"Model {args.model} expects spconv_3d format, but dataset has {train_dataset.format_type}"
                )
        else:
            if train_dataset.format_type not in ["spconv_2d", "spconv_2d_unbinned"]:
                raise ValueError(
                    f"Model {args.model} expects spconv_2d or spconv_2d_unbinned format, "
                    f"but dataset has {train_dataset.format_type}"
                )
        print(f"Using {train_dataset.format_type} format with {args.model}")

        return train_dataset, val_dataset, test_dataset
    else:
        # Use original dataset and loader
        train_path = main_path + "/preprocessed/train_data_metadata.json"
        test_path = main_path + "/preprocessed/test_data_metadata.json"
        val_path = main_path + "/preprocessed/val_data_metadata.json"

        train_dataset = ChunkedPreprocessedDataset(train_path, max_chunks_in_memory=mem_chunk)
        val_dataset = ChunkedPreprocessedDataset(val_path, max_chunks_in_memory=mem_chunk)
        test_dataset = ChunkedPreprocessedDataset(test_path, max_chunks_in_memory=mem_chunk)

        return train_dataset, val_dataset, test_dataset


def create_data_loaders(train_dataset, val_dataset, test_dataset, args, device):
    """
    Create data loaders for train, validation, and test datasets.

    Args:
        train_dataset, val_dataset, test_dataset: Dataset objects
        args: Parsed arguments containing batch_size and model type
        device: Device to use for training ("cuda" or "cpu")

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    batch_size = args.batch_size

    if args.model.startswith("SpConv_"):
        # Use SpConv data loaders
        train_loader = get_dataloader(train_dataset, batch_size=batch_size,
         device=device, shuffle=False, num_workers=0)
        val_loader = get_dataloader(val_dataset, batch_size=batch_size, 
        device=device, shuffle=False, num_workers=0)
        test_loader = get_dataloader(test_dataset, batch_size=batch_size,
         device=device, shuffle=False, num_workers=0)
    else:
        # Use regular PyTorch data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=1,
            pin_memory=(device == "cuda"),
            persistent_workers=False,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, num_workers=1, 
            pin_memory=(device == "cuda"), persistent_workers=False
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, num_workers=1,
             pin_memory=(device == "cuda"), persistent_workers=False
        )

    return train_loader, val_loader, test_loader


def create_optimizer(model, args):
    """
    Create optimizer based on arguments.

    Args:
        model: PyTorch model
        args: Parsed arguments containing optimizer, learning_rate, and weight_decay

    Returns:
        PyTorch optimizer
    """
    if args.optimizer == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), 
        lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(model.parameters(),
         lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.learning_rate, momentum=0.9,
             weight_decay=args.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    return optimizer
