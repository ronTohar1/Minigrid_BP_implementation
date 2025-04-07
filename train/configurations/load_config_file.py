import yaml
from dataclasses import fields
from train.configurations.base_configuration import BaseConfiguration

def load_config_from_wandb_config_file(config_class, config_path) -> BaseConfiguration:
    with open(config_path, 'r') as file:
        data = yaml.safe_load(file)
    
    config = [(key, value["value"]) for (key, value) in list(data.items())[1:-1]]
    dataclass_fields = {f.name for f in fields(config_class)}
    config = [item for item in config if item[0] in dataclass_fields] 
    config = dict(config)
    
    config_instance = config_class(**config)

    return config_instance