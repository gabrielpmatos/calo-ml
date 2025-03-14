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
        # Check if the required fields exist
        if "jets" not in h5_file:
            print("ERROR: 'jets' group not found in the file!")
            return

        jets = h5_file["jets"]
        if "particle_mass" not in jets:
            print("ERROR: 'particle_mass' dataset not found in 'jets' group!")
            return

        # Get mass values
        masses = jets["particle_mass"][:]

        # Get truth labels if available
        if "truth_label" in jets:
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
        print("\nOther fields in 'jets' group:")
        for key in jets.keys():
            if key != "particle_mass" and key != "truth_label":
                try:
                    data = jets[key][:]
                    print(f"  {key}: Shape {data.shape}, Type {data.dtype}")

                    # If field has numeric data, show min/max
                    if np.issubdtype(data.dtype, np.number):
                        print(f"    Range: {data.min()} to {data.max()}")

                        # If field might be a potential mass indicator
                        if "mass" in key or "energy" in key or "e" == key:
                            unique_vals = np.unique(data)
                            if len(unique_vals) < 20:
                                print(f"    Unique values: {unique_vals}")
                            else:
                                print(f"    Unique values: {len(unique_vals)} values (too many to display)")
                except Exception as e:
                    print(f"  {key}: Error reading - {e}")

        print("\nAnalysis complete!")


if __name__ == "__main__":
    analyze_mass_distribution(H5_PATH)
