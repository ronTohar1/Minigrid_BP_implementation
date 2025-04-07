import subprocess
import argparse
import os
from dataclasses import asdict
import tyro
from train.configurations.dqn_configuration import DQNConfiguration
import itertools
import random

def run_config(args:DQNConfiguration, slow=False, num_runs=1):


    run_string = ""
    for k,v in asdict(args).items():
        if v is not None and v != "":
            if v is True:
                run_string += f"--{k} "
            elif v is not False:            
                run_string += f"--{k} {v} "
        
    for i in range(num_runs):
        if slow:
            os.system('sbatch --qos=achiya --partition=rtx2080 ' + 'train.sh ' + run_string)
        else:
            r = subprocess.run(['sbatch','train.sh', run_string])
    print(run_string)
    print("Slow:\n" if slow else "Fast:\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slow",'-s', action="store_true", help="Run the jobs on the slow queue")
    parser.add_argument("--num_runs",'-n', type=int, default=1, help="Number of runs to do for each config")

    args = parser.parse_args()  

    slow = args.slow
    num_runs = args.num_runs

    for dqn_config in dqn_configurations:
        print("Starting to run config\n", dqn_config)
        run_config(dqn_config, slow, num_runs)


learning_rate = [1,0.001,0.01,0.0005]
tau = [0.8,0.7,0.9, 0.95]
buffer_size = [20_000, 10_000, 30_000]
batch_size = [128, 256, 512]
learning_starts = [15_000, 10_000]
network_architecture = ["[128,128]"]
features_dim = [128,256,512,64]
train_frequency = [10,50,100]
exploration_fraction = [0.4, 0.5,0.6, 0.3, 0.2]
seeds = [random.randint(0,1000)]

num_combinations = 8

# Generate random combinations
all_combinations = list(itertools.product(learning_rate, 
                                          tau, 
                                          buffer_size, 
                                          batch_size, 
                                          learning_starts, 
                                          network_architecture, 
                                          features_dim,
                                          train_frequency,
                                          exploration_fraction,
                                          seeds
                                          ))
random_combinations = random.sample(all_combinations, num_combinations)

dqn_configurations = []
# Iterate over the randomly chosen combinations
for idx, (lr, tau, buf_size, batch_size, learn_starts, net_arch, feat_dim, train_freq, explor_frac, seed) in enumerate(random_combinations):
    dqn_configurations.append(DQNConfiguration(learning_rate=lr,
                                               tau=tau,
                                               buffer_size=buf_size,
                                               batch_size=batch_size,
                                               learning_starts=learn_starts,
                                               network_architecture=net_arch,
                                               feature_extractor_final_dim=feat_dim,
                                               train_frequency=train_freq,
                                               exploration_fraction=explor_frac,
                                               seed=random.randint(0,10000)))

if __name__ == "__main__":
    main()

