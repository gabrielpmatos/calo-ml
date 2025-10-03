"""
Configuration management for CNN training.
Supports YAML configuration files with environment variable substitution.
"""

import yaml
import os
import argparse


def load_config(config_path):
    """
    Load configuration from YAML file with environment variable substitution.

    Args:
        config_path: Path to YAML configuration file

    Returns:
        dict: Configuration dictionary
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Substitute environment variables
    config = _substitute_env_vars(config)
    return config


def _substitute_env_vars(obj):
    """Recursively substitute environment variables in configuration."""
    if isinstance(obj, dict):
        return {k: _substitute_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_substitute_env_vars(item) for item in obj]
    elif isinstance(obj, str):
        return os.path.expandvars(obj)
    else:
        return obj


def config_to_args(config):
    """
    Convert configuration dictionary to argparse Namespace.

    Args:
        config: Configuration dictionary

    Returns:
        argparse.Namespace: Arguments namespace
    """
    # Create a namespace with default values
    args = argparse.Namespace()

    # Set configuration values as attributes
    for key, value in config.items():
        setattr(args, key.replace("-", "_"), value)

    return args


def merge_config_with_args(config, cli_args):
    """
    Merge YAML configuration with command line arguments.
    Command line arguments take precedence over config file.

    Args:
        config: Configuration dictionary from YAML
        cli_args: Parsed command line arguments

    Returns:
        argparse.Namespace: Merged arguments
    """
    # Start with config values
    merged_args = config_to_args(config)

    # Override with CLI arguments (only if they were explicitly set)
    cli_dict = vars(cli_args)
    for key, value in cli_dict.items():
        if value is not None:
            setattr(merged_args, key, value)

    return merged_args
