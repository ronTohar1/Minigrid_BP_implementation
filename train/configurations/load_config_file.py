import yaml

def load_config_from_wandb_config_file(config_class, config_path):
    with open(config_path, 'r') as file:
        data = yaml.safe_load(file)
    
    config = [(key, value["value"]) for (key, value) in list(data.items())[1:-1]]
    config = dict(config)
    config_instance = config_class(**config)

    return config_instance