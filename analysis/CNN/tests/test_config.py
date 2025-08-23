"""
Tests for the config module.
"""

import sys
import os
import tempfile
import argparse

# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import load_config, config_to_args, merge_config_with_args


def test_config_loading():
    """Test YAML configuration loading."""
    print("Testing config loading...")

    # Create a temporary YAML config file
    config_content = """
model: SpConv_SS3L_3D
batch_size: 32
learning_rate: 0.001
epochs: 10
optimizer: Adam
alpha: 1.0
beta: 0.3
dataset: multiTask
job_id: test_job
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(config_content)
        temp_path = f.name

    try:
        # Test loading config
        config = load_config(temp_path)
        print("✓ Config loaded successfully")

        # Verify config contents
        expected_keys = [
            "model",
            "batch_size",
            "learning_rate",
            "epochs",
            "optimizer",
            "alpha",
            "beta",
            "dataset",
            "job_id",
        ]
        for key in expected_keys:
            if key in config:
                print(f"✓ Config contains key: {key}")
            else:
                print(f"✗ Config missing key: {key}")

        # Test config to args conversion
        args = config_to_args(config)
        print("✓ Config converted to args successfully")

        # Verify args attributes
        if hasattr(args, "model") and args.model == "SpConv_SS3L_3D":
            print("✓ Args contains correct model")
        else:
            print("✗ Args missing or incorrect model")

    except Exception as e:
        print(f"✗ Error in config testing: {e}")

    finally:
        # Clean up temporary file
        os.unlink(temp_path)


def test_config_merge():
    """Test merging config with CLI arguments."""
    print("Testing config merge with CLI args...")

    # Mock config
    config = {"model": "SpConv_SS3L", "batch_size": 16, "learning_rate": 0.001}

    # Mock CLI args
    cli_args = argparse.Namespace()
    cli_args.model = "SpConv_SS3L_3D"  # Override model
    cli_args.batch_size = None  # Don't override batch_size
    cli_args.epochs = 20  # New parameter

    try:
        merged_args = merge_config_with_args(config, cli_args)

        # Check that CLI args override config
        if merged_args.model == "SpConv_SS3L_3D":
            print("✓ CLI arg correctly overrides config")
        else:
            print("✗ CLI arg did not override config")

        # Check that config values are preserved when CLI is None
        if merged_args.batch_size == 16:
            print("✓ Config value preserved when CLI is None")
        else:
            print("✗ Config value not preserved")

        # Check new CLI parameter is added
        if hasattr(merged_args, "epochs") and merged_args.epochs == 20:
            print("✓ New CLI parameter added correctly")
        else:
            print("✗ New CLI parameter not added")

    except Exception as e:
        print(f"✗ Error in config merge testing: {e}")


if __name__ == "__main__":
    test_config_loading()
    test_config_merge()
    print("Config tests completed!")
