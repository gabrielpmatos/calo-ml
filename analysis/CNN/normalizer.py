import torch


class CalorimeterNormalizer:
    """
    Handles normalization strategies for calorimeter data
    """

    def __init__(self, strategy="layer_wise"):
        """
        Initialize normalizer with chosen strategy

        Args:
            strategy (str): Normalization strategy
                - 'layer_wise': Normalize each calorimeter layer independently
                - 'global': Apply global normalization across all layers
                - 'log': Log-transform followed by standardization
                - 'robust': Use robust scaling with quantiles
        """
        self.strategy = strategy
        self.layer_stats = None
        self.global_stats = None

    def fit(self, data):
        """
        Calculate normalization parameters from training data

        Args:
            data (torch.Tensor): Shape (batch_size, n_layers, height, width)
        """
        if self.strategy == "layer_wise":
            # Calculate per-layer statistics
            means = []
            stds = []
            for layer in range(data.shape[1]):  # For each calorimeter layer
                layer_data = data[:, layer, :, :]
                means.append(layer_data[layer_data != 0].mean().item())
                stds.append(layer_data[layer_data != 0].std().item())

            self.layer_stats = {"means": torch.tensor(means), "stds": torch.tensor(stds)}

        elif self.strategy == "global":
            # Calculate global statistics
            non_zero_mask = data != 0
            self.global_stats = {"mean": data[non_zero_mask].mean().item(), "std": data[non_zero_mask].std().item()}

        elif self.strategy == "log":
            # For log transform, we'll need minimum non-zero value
            non_zero_mask = data != 0
            self.global_stats = {"min": data[non_zero_mask].min().item(), "max": data.max().item()}

        elif self.strategy == "robust":
            # Calculate quantile-based statistics for robust scaling
            non_zero_mask = data != 0
            q1 = torch.quantile(data[non_zero_mask], 0.25)
            q3 = torch.quantile(data[non_zero_mask], 0.75)
            self.global_stats = {"q1": q1.item(), "q3": q3.item(), "iqr": (q3 - q1).item()}

    def transform(self, data):
        """
        Apply normalization to the data

        Args:
            data (torch.Tensor): Shape (batch_size, n_layers, height, width)
        """
        if self.strategy == "layer_wise":
            normalized = data.clone()
            for layer in range(data.shape[1]):
                mask = data[:, layer, :, :] != 0
                normalized[:, layer, :, :][mask] = (
                    data[:, layer, :, :][mask] - self.layer_stats["means"][layer]
                ) / self.layer_stats["stds"][layer]
            return normalized

        elif self.strategy == "global":
            mask = data != 0
            normalized = data.clone()
            normalized[mask] = (data[mask] - self.global_stats["mean"]) / self.global_stats["std"]
            return normalized

        elif self.strategy == "log":
            # Add small epsilon to avoid log(0)
            epsilon = self.global_stats["min"] / 100
            mask = data != 0
            normalized = data.clone()
            normalized[mask] = torch.log(data[mask] + epsilon)
            # Standardize after log transform
            normalized[mask] = (normalized[mask] - normalized[mask].mean()) / normalized[mask].std()
            return normalized

        elif self.strategy == "robust":
            mask = data != 0
            normalized = data.clone()
            normalized[mask] = (data[mask] - self.global_stats["q1"]) / self.global_stats["iqr"]
            return normalized


def apply_normalization(train_data, val_data, test_data=None, strategy="layer_wise"):
    """
    Convenience function to normalize all datasets consistently

    Args:
        train_data (torch.Tensor): Training data
        val_data (torch.Tensor): Validation data
        test_data (torch.Tensor, optional): Test data
        strategy (str): Normalization strategy
    """
    normalizer = CalorimeterNormalizer(strategy=strategy)

    # Fit on training data only to avoid data leakage
    normalizer.fit(train_data)

    # Transform all datasets
    normalized_train = normalizer.transform(train_data)
    normalized_val = normalizer.transform(val_data)
    normalized_test = normalizer.transform(test_data) if test_data is not None else None

    return normalized_train, normalized_val, normalized_test, normalizer
