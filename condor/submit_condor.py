import os
import time
import argparse

# Defaults to maximum 1k events per batch job
NEVENTS_PER_BATCH = 1000

# ===================================================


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
        batches = [NEVENTS_PER_BATCH for batch in range(n_events // NEVENTS_PER_BATCH)]
        if remainder_batch != 0:
            batches += [remainder_batch]

    # seeds = random.shuffle(list(range(0, len(batches)) + random.randint(0, 1000))

    for i, batch_size in enumerate(batches):
        idx = f"{i}".zfill(3)

        # Condor arguments
        args = open("args.txt", "w")
        os.system(
            f"echo '{batch_size} {particle} {energy} {alp_mass} {seed} {out_prefix}_seed_{seed}_idx_{idx}' >> args.txt"
        )
        args.close()

        # Condor submit script
        # Basic options + logs
        submit = open("submit.sub", "w")
        os.system("echo '#!/bin/bash' >> submit.sub")
        os.system("echo 'executable            = condor_gen.sh' >> submit.sub")
        os.system("echo 'output                = logs/logs.$(ClusterId).$(ProcId).out' >> submit.sub")
        os.system("echo 'error                 = logs/logs.$(ClusterId).$(ProcId).err' >> submit.sub")
        os.system("echo 'log                   = logs/logs.$(ClusterId).log' >> submit.sub")
        os.system("echo 'universe         = vanilla' >> submit.sub")
        os.system("echo '' >> submit.sub")

        # Transfer files
        os.system("echo 'should_transfer_files = IF_NEEDED' >> submit.sub")
        os.system("echo 'when_to_transfer_output = ON_EXIT' >> submit.sub")
        os.system(f"echo 'initialdir = {cwd}' >> submit.sub")
        os.system("echo 'transfer_input_files = $(initialdir)/run_g4.sh, $(initialdir)/macro.in' >> submit.sub")
        os.system(f"echo 'transfer_output_files = {out_prefix}_seed_{seed}_idx_{idx}.root' >> submit.sub")

        # For UChicago Tier3 small jobs should run in the short queue
        # if batch_size < 2001:
        #    os.system("""echo '+queue="short"' >> submit.sub""")

        # Some additional node specs
        os.system("echo 'request_memory = 4GB' >> submit.sub")
        os.system("echo 'request_cpus = 1' >> submit.sub")

        # Arguments
        os.system("echo 'queue arguments from args.txt' >> submit.sub")
        submit.close()

        # Submit to condor
        os.system("condor_submit submit.sub")
        time.sleep(0.2)

        # For each job increase seed by one
        seed += 1


if __name__ == "__main__":
    main()
