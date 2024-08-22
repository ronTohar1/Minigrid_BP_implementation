from dataclasses import dataclass, field, asdict
from train.configurations.dqn_configuration import DQNConfiguration
import tyro


def kaka():
    args = tyro.cli(DQNConfiguration)
    print(asdict(args))
    
    # print(SomeConfig([1,2,3]))
    

    


if __name__ == "__main__":
    kaka()
