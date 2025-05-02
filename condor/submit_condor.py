import os
import argparse

# Defaults to maximum 1k events per batch job
NEVENTS_PER_BATCH = 250 # 1000

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--n_events", type=int, default=10000, help="Total number of events to generate.")
    parser.add_argument("-p", "--particle", default="e-", help="Particle to shoot from particle gun.")
    parser.add_argument("-a", "--alp_mass", default=0.1, help="ALP mass to generate (in GeV).")
    parser.add_argument("-e", "--energy", default=50, help="Particle energy to generate from particle gun (in GeV).")
    parser.add_argument("-s", "--seed", type=int, default=0, help="Random seed for the jobs.")
    parser.add_argument("-o", "--out_prefix", help="Output file prefix.")

    options = parser.parse_args()

    # Collects arguments
    if options.particle not in ["e-", "e+", "gamma", "pi0", "Zd", "ALP"]:
        raise ValueError("Please select a valid particle from [e-, e+, gamma, pi0, Zd, ALP].")

    if options.out_prefix is None:
        raise ValueError("You must provide an output file prefix.")

    n_events = options.n_events
    particle = options.particle
    energy = options.energy
    alp_mass = options.alp_mass
    seed = options.seed
    out_prefix = options.out_prefix
    cwd = os.getcwd()

    # Sets up batches for submission
    if n_events < NEVENTS_PER_BATCH:
        batches = [n_events]
    else:
        remainder_batch = n_events % NEVENTS_PER_BATCH
        batches = [NEVENTS_PER_BATCH for _ in range(n_events // NEVENTS_PER_BATCH)]
        if remainder_batch != 0:
            batches.append(remainder_batch)

    # Create arguments file
    args_file = os.path.join(cwd, "args.txt")
    with open(args_file, "w") as args:
        for i, batch_size in enumerate(batches):
            idx = f"{i}".zfill(3)
            args.write(f"{batch_size} {particle} {energy} {alp_mass} {seed} {out_prefix}_seed_{seed}_idx_{idx}\n")
            seed += 1

    # Create Condor submit file
    submit_file = os.path.join(cwd, "submit.sub")
    with open(submit_file, "w") as submit:
        submit.write(
            f"""
            executable            = condor_gen.sh
            arguments             = $(batch_size) $(particle) $(energy) $(alp_mass) $(seed) $(output_file)
            output                = logs/logs.$(ClusterId).$(ProcId).out
            error                 = logs/logs.$(ClusterId).$(ProcId).err
            log                   = logs/logs.$(ClusterId).log
            universe              = vanilla

            should_transfer_files = IF_NEEDED
            when_to_transfer_output = ON_EXIT
            initialdir            = {cwd}
            transfer_input_files  = $(initialdir)/run_g4.sh, $(initialdir)/macro.in
            transfer_output_files = $(output_file)
            request_memory        = 6GB
            request_cpus          = 8

            queue arguments from args.txt
            """
        )

    print(f"Condor submission file created: {submit_file}")
    print(f"Arguments file created: {args_file}")

    # Submit to Condor
    os.system(f"condor_submit {submit_file}")

if __name__ == "__main__":
    main()

