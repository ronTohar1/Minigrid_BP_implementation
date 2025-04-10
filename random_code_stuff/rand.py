# from minigrid.core.grid import Grid
# from minigrid.core.world_object import Wall, Key, Door, Floor
# import matplotlib.pyplot as plt
# import bppy as bp
# from minigrid_implementation.state_bthreads.empty_env_state import EmptyEnv
# from minigrid_implementation.environment_initilization import create_minigrid_env
# from minigrid_implementation.utilities import Orientation, EnvironmentNames


# def render_stuff():
#     grid = Grid(7,7)
#     grid.set(5,5, None)
#     grid.set(3,1, Door("yellow"))
#     img = grid.render(32, (0,0), 0)
#     plt.imshow(img)
#     plt.show()
#     print(grid.encode())
    
    
# def watch_obs():
#     empty_env = EmptyEnv((3,3),(1,1),Orientation.RIGHT, 5,5)
#     state = empty_env.get_env_state()
#     env = create_minigrid_env(EnvironmentNames.empty5x5, render_mode="human")
#     obs,_ = env.reset()
#     # env.render()
    # print(env.observation_space)

def more_rand():
    import torch
    from minigrid_implementation.bp_minigrid_feature_extractor import BPMinigridFeatureExtractor
    from gymnasium import spaces
    import numpy as np
    x = torch.randn(3,10,10)
    y = torch.randn(6)
    a = BPMinigridFeatureExtractor(spaces.Box(0, 1, (3,10,10), dtype=np.float32), 6)
    print(a.linear)
    print(a.linear(x))

if __name__ == "__main__":
    more_rand()
