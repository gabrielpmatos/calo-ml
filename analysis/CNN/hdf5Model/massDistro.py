import h5py
import numpy as np
import matplotlib.pyplot as plt
import os

# Define the path to your HDF5 file
H5_PATH = "/data/azamer/ALP_HDF5/single_photon_alp_gnn_TEST.h5"


def analyze_mass_distribution(h5_path):
    """
    Detailed analysis of the particle_mass field in the HDF5 file
    """
    if not os.path.exists(h5_path):
        print(f"ERROR: File {h5_path} not found!")
        return

    print(f"Analyzing mass distribution in {h5_path}...")

    with h5py.File(h5_path, "r") as h5_file:
        # Check if the required groups exist
        if "jets" not in h5_file:
            print("ERROR: 'jets' group not found in the file!")
            return

        jets = h5_file["jets"]

        # Print the dataset information to help debug
        print("\nJets dataset info:")
        print(f"Shape: {jets.shape}")
        print(f"Data type: {jets.dtype}")

        # Based on file_structure.json, the fields should be accessible via column names
        fields = jets.dtype.names
        print(f"Available fields: {fields}")

        if "particle_mass" not in fields:
            print("ERROR: 'particle_mass' field not found in 'jets' dataset!")
            return

        # Get mass values
        masses = jets["particle_mass"][:]

        # Get truth labels if available
        if "truth_label" in fields:
            labels = jets["truth_label"][:]
            has_labels = True
        else:
            has_labels = False

        # Print basic statistics
        print("\nMass Distribution Statistics:")
        print(f"Number of samples: {len(masses)}")
        print(f"Mass range: {masses.min():.6f} to {masses.max():.6f} GeV")

        # Identify unique mass values
        unique_masses = np.unique(masses)
        print(f"Number of unique mass values: {len(unique_masses)}")

        # If there are too many unique values, just show a summary
        if len(unique_masses) > 20:
            print(f"Too many unique values to display individually ({len(unique_masses)} values)")
            # Show the top 10 most common values
            unique, counts = np.unique(masses, return_counts=True)
            sorted_indices = np.argsort(counts)[::-1]  # Sort by count in descending order

            print("Top 10 most common mass values:")
            for i in range(min(10, len(unique))):
                idx = sorted_indices[i]
                mass_val = unique[idx]
                count = counts[idx]
                percentage = (count / len(masses)) * 100
                print(f"  Mass {mass_val:.6f} GeV: {count} samples ({percentage:.2f}%)")
        else:
            # Print all unique values if there aren't too many
            print(f"Unique mass values: {unique_masses}")

            # Count occurrences of each unique mass
            for mass in unique_masses:
                count = np.sum(masses == mass)
                percentage = (count / len(masses)) * 100
                print(f"  Mass {mass:.6f} GeV: {count} samples ({percentage:.2f}%)")

                # If we have labels, check class distribution for this mass
                if has_labels:
                    mask = masses == mass
                    mass_labels = labels[mask]
                    label_counts = np.bincount(mass_labels.astype(int))

                    label_info = []
                    for label, count in enumerate(label_counts):
                        if count > 0:
                            label_info.append(f"Class {label}: {count}")

                    print(f"    Class distribution: {', '.join(label_info)}")

        # Plot histogram of masses
        plt.figure(figsize=(12, 8))

        # If we have labels, show a stacked histogram
        if has_labels:
            # Get unique labels
            unique_labels = np.unique(labels)

            # Set up colors and labels
            colors = ["blue", "orange", "green", "red", "purple"]
            label_names = {0: "γ (Background)", 1: "ALPs (Signal)"}

            # Create stacked histogram
            for i, label in enumerate(unique_labels):
                mask = labels == label
                label_name = label_names.get(int(label), f"Class {int(label)}")
                plt.hist(
                    masses[mask],
                    bins=50,
                    alpha=0.7,
                    label=f"{label_name} (N={sum(mask)})",
                    color=colors[i % len(colors)],
                )
        else:
            # Simple histogram if no labels
            plt.hist(masses, bins=50)

        plt.xlabel("Particle Mass (GeV)", fontsize=14)
        plt.ylabel("Count", fontsize=14)
        plt.title("Distribution of Particle Masses", fontsize=16)
        plt.grid(True, alpha=0.3)

        if has_labels:
            plt.legend()

        plt.tight_layout()
        plt.savefig("mass_distribution.png", dpi=300)
        print("Mass distribution plot saved to mass_distribution.png")

        # Check for other fields in jets that might contain relevant information
        print("\nOther potentially relevant fields in 'jets' dataset:")
        for field in fields:
            if field != "particle_mass" and field != "truth_label":
                try:
                    data = jets[field][:]
                    print(f"  {field}: Type {data.dtype}")

                    # If field has numeric data, show min/max
                    if np.issubdtype(data.dtype, np.number):
                        print(f"    Range: {data.min()} to {data.max()}")

                        # If field might be a potential mass indicator
                        if (
                            "mass" in field.lower()
                            or "energy" in field.lower()
                            or field.lower() == "e"
                            or field.lower().endswith("e")
                        ):
                            unique_vals = np.unique(data)
                            if len(unique_vals) < 20:
                                print(f"    Unique values: {unique_vals}")
                            else:
                                print(f"    Unique values: {len(unique_vals)} values (too many to display)")
                except Exception as e:
                    print(f"  {field}: Error reading - {e}")

        print("\nAnalysis complete!")


if __name__ == "__main__":
    analyze_mass_distribution(H5_PATH)
