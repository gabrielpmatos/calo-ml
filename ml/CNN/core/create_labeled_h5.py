#!/usr/bin/env python3
"""
Complete workflow to create HDF5 with CNN scores while preserving ROC score.

This script provides two methods:
1. Sequential matching (fast, works if preprocessing order matches HDF5 order)
2. Direct processing (slower, but guaranteed to match if preprocessing params are correct)

Usage:
    # Method 1: Verify sequential matching first
    python create_labeled_h5.py --verify-only \
        --model-path output/SpConv_SS3L/best_model.pth \
        --tensor-metadata $ALP_DATA_PATH/rawCords/preprocessed/test_data_metadata_spconv.json \
        --input-h5 $ALP_DATA_PATH/test.h5

    # If verification passes, use fast method
    python create_labeled_h5.py --method sequential \
        --model-path output/SpConv_SS3L/best_model.pth \
        --tensor-metadata $ALP_DATA_PATH/rawCords/preprocessed/test_data_metadata_spconv.json \
        --input-h5 $ALP_DATA_PATH/test.h5 \
        --output-h5 $ALP_DATA_PATH/test_with_cnn_scores.h5

    # If verification fails, use direct method
    python create_labeled_h5.py --method direct \
        --model-path output/SpConv_SS3L/best_model.pth \
        --input-h5 $ALP_DATA_PATH/test.h5 \
        --output-h5 $ALP_DATA_PATH/test_with_cnn_scores.h5
"""

import argparse
import os
import sys


def verify_sequential_matching(model_path, tensor_metadata, input_h5):
    """Verify if tensor order matches HDF5 order."""
    print("="*70)
    print("VERIFYING SEQUENTIAL MATCHING")
    print("="*70)

    from verify_event_order import verify_sequential_matching as verify_fn

    result = verify_fn(tensor_metadata, input_h5, n_check=5000)

    return result


def create_h5_sequential(model_path, tensor_metadata, input_h5, output_h5, field_name):
    """Use sequential matching (assumes tensor index i = HDF5 event i)."""
    print("="*70)
    print("CREATING LABELED HDF5 USING SEQUENTIAL MATCHING")
    print("="*70)

    # Import here to avoid loading if not needed
    from add_cnn_scores import main as add_scores_main
    import sys

    # Override sys.argv to pass arguments
    old_argv = sys.argv
    sys.argv = [
        "add_cnn_scores.py",
        "--model-path", model_path,
        "--test-data", tensor_metadata,
        "--input-h5", input_h5,
        "--output-h5", output_h5,
        "--field-name", field_name,
        "--batch-size", "64"
    ]

    try:
        add_scores_main()
    finally:
        sys.argv = old_argv

    print(f"\n✅ Created labeled HDF5 at: {output_h5}")


def create_h5_direct(model_path, input_h5, output_h5, field_name):
    """Use direct processing (processes HDF5 events on-the-fly)."""
    print("="*70)
    print("CREATING LABELED HDF5 USING DIRECT PROCESSING")
    print("="*70)

    from add_cnn_scores_direct import main as add_scores_direct_main
    import sys

    old_argv = sys.argv
    sys.argv = [
        "add_cnn_scores_direct.py",
        "--model-path", model_path,
        "--input-h5", input_h5,
        "--output-h5", output_h5,
        "--field-name", field_name
    ]

    try:
        add_scores_direct_main()
    finally:
        sys.argv = old_argv

    print(f"\n✅ Created labeled HDF5 at: {output_h5}")


def main():
    parser = argparse.ArgumentParser(
        description="Create HDF5 with CNN scores",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument("--model-path", required=True,
                       help="Path to trained model (.pth file)")
    parser.add_argument("--input-h5", required=True,
                       help="Input HDF5 file path")
    parser.add_argument("--output-h5",
                       help="Output HDF5 file path (not needed for --verify-only)")
    parser.add_argument("--tensor-metadata",
                       help="Path to tensor metadata JSON (required for sequential method)")
    parser.add_argument("--method", choices=["sequential", "direct"],
                       help="Method to use: 'sequential' (fast) or 'direct' (robust)")
    parser.add_argument("--field-name", default="cnn_score",
                       help="Name for CNN score field in output HDF5")
    parser.add_argument("--verify-only", action="store_true",
                       help="Only verify sequential matching, don't create output")

    args = parser.parse_args()

    # Verify-only mode
    if args.verify_only:
        if not args.tensor_metadata:
            print("Error: --tensor-metadata required for verification")
            sys.exit(1)

        result = verify_sequential_matching(args.model_path, args.tensor_metadata, args.input_h5)

        if result:
            print("\n" + "="*70)
            print("RECOMMENDATION: Use --method sequential for fast processing")
            print("="*70)
            sys.exit(0)
        else:
            print("\n" + "="*70)
            print("RECOMMENDATION: Use --method direct for accurate results")
            print("="*70)
            sys.exit(1)

    # Create labeled HDF5
    if not args.output_h5:
        print("Error: --output-h5 required when not using --verify-only")
        sys.exit(1)

    if not args.method:
        print("Error: --method required when not using --verify-only")
        sys.exit(1)

    if args.method == "sequential":
        if not args.tensor_metadata:
            print("Error: --tensor-metadata required for sequential method")
            sys.exit(1)

        # Verify first
        print("Verifying sequential matching before processing...")
        if not verify_sequential_matching(args.model_path, args.tensor_metadata, args.input_h5):
            print("\n⚠️  WARNING: Sequential matching verification failed!")
            print("Consider using --method direct instead")
            response = input("Continue anyway? (y/N): ")
            if response.lower() != 'y':
                sys.exit(1)

        create_h5_sequential(args.model_path, args.tensor_metadata,
                            args.input_h5, args.output_h5, args.field_name)

    elif args.method == "direct":
        create_h5_direct(args.model_path, args.input_h5,
                        args.output_h5, args.field_name)

    print("\n" + "="*70)
    print("WORKFLOW COMPLETE")
    print("="*70)
    print(f"Output file: {args.output_h5}")
    print(f"\nTo verify ROC score is preserved, run:")
    print(f"  python rocCurveAnalysis.py --input-h5 {args.output_h5}")


if __name__ == "__main__":
    main()
