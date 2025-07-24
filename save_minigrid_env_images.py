import os
import gymnasium as gym
import minigrid
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper

# Ensure the output directory exists
output_dir = 'minigrid_env_images'
os.makedirs(output_dir, exist_ok=True)

env_names = [
    ('MiniGrid-Empty-6x6-v0', 'empty6x6.png'),
    ('MiniGrid-DoorKey-6x6-v0', 'doorkey6x6.png'),
    ('MiniGrid-BlockedUnlockPickup-v0', 'blockedunlockpickup.png'),
    ('MiniGrid-DoorKey-8x8-v0', 'doorkey8x8.png'),
]

for env_name, filename in env_names:
    print(f'Processing {env_name}...')
    env = gym.make(env_name, render_mode='rgb_array')
    env = FullyObsWrapper(env)
    env = ImgObsWrapper(env)
    obs, info = env.reset()
    img = env.render()
    # Save the image
    from PIL import Image
    im = Image.fromarray(img)
    im.save(os.path.join(output_dir, filename))
    env.close()
    print(f'Saved image to {os.path.join(output_dir, filename)}') 