#!/usr/bin/env python3
"""
Run all tests for the modular CNN training system.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_all_tests():
    """Run all available tests."""
    print("=" * 50)
    print("Running modular CNN training tests")
    print("=" * 50)

    try:
        print("\n1. Testing models module...")
        from test_models import test_create_model

        test_create_model()

    except ImportError as e:
        print(f"✗ Could not import models test: {e}")
    except Exception as e:
        print(f"✗ Error in models test: {e}")

    try:
        print("\n2. Testing config module...")
        from test_config import test_config_loading, test_config_merge

        test_config_loading()
        test_config_merge()

    except ImportError as e:
        print(f"✗ Could not import config test: {e}")
    except Exception as e:
        print(f"✗ Error in config test: {e}")

    print("\n" + "=" * 50)
    print("Test run completed!")
    print("Note: Some tests may fail locally due to missing dependencies.")
    print("Full testing should be done on lxplus-gpu.cern.ch with proper environment.")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()
