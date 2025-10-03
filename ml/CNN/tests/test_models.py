"""
Tests for the models module.
"""

import sys
import os

# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.models import create_model


def test_create_model():
    """Test model creation for different architectures."""
    print("Testing model creation...")

    # Test different model types with appropriate input shapes
    test_cases = [
        ("SpConv_SS3L", (2, 144, 64)),
        ("SpConv_SS3L_3D", (144, 64, 3)),
    ]

    for model_name, input_shape in test_cases:
        try:
            print(f"Testing {model_name} with input shape {input_shape}...")
            model = create_model(model_name, input_shape)
            print(f"✓ {model_name} created successfully")

            # Test that model is callable
            if hasattr(model, "forward"):
                print(f"✓ {model_name} has forward method")

        except Exception as e:
            print(f"✗ Error creating {model_name}: {e}")

    # Test unknown model
    try:
        create_model("UnknownModel", (1, 64, 64))
        print("✗ Should have raised ValueError for unknown model")
    except ValueError:
        print("✓ Correctly raised ValueError for unknown model")
    except Exception as e:
        print(f"✗ Unexpected error for unknown model: {e}")


if __name__ == "__main__":
    test_create_model()
    print("Model tests completed!")
