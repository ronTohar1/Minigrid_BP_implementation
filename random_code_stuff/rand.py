from minigrid.core.grid import Grid
from minigrid.core.world_object import Wall
import matplotlib.pyplot as plt


def kaka():
    grid = Grid(7,7)
    # grid.wall_rect(1,1,1,1)
    grid.set(0,0,Wall())
    img = grid.render(32, (0,0), 0)
    plt.imshow(img)
    plt.show()

    
   
    
    
    

    


if __name__ == "__main__":
    kaka()
