import bppy as bp
from bppy.gym import *
import numpy as np
from utilities import *
from minigrid_events import *
from component_bthreads import *
from component_bthreads.key_bthreads import *
from component_bthreads.door_bthreads import *
from component_bthreads.map_bthreads import *
from component_bthreads.agent_bthreads import *

# b-thread for the agent, requesting actions based on the current location
@bp.thread
def random_agent(orientation):
    e = yield bp.sync(waitFor=bp.EventSetList([move_event, rotate_event]))
    while True:
        if e in move_event or e in rotate_event:
            i,j = e.data["i"], e.data["j"]
        if e in rotate_event:
            orientation = e.data["orientation"]
            
        forward_loc = get_forward_location([i,j], orientation)
        events = [ 
                #    Pickup(*forward_loc), 
                #    Drop(*forward_loc),
                   Move(*forward_loc), 
                   Rotate(i,j,np.random.choice(get_allowed_orientations(orientation))),
                #    Close(*forward_loc), Open(*forward_loc)
                ]
        e = yield bp.sync(request=events, waitFor=bp.All())     


@bp.thread
def request_move(priority=1):
    while True:
        events = [Move(i,j) for i in range(ROWS) for j in range(COLS)]
        e = yield bp.sync(request=events, priority=priority)

@bp.thread
def request_open(priority=1):
    while True:
        events = [Open(i,j) for i in range(ROWS) for j in range(COLS)]
        e = yield bp.sync(request=events, priority=priority)


@bp.thread
def request_close(priority=1):
    while True:
        events = [Close(i,j) for i in range(ROWS) for j in range(COLS)]
        e = yield bp.sync(request=events, priority=priority)

@bp.thread
def scenario_1():
    # yield bp.sync(request=Pickup(2,0))
    yield bp.sync(request=Move(1,0))
    yield bp.sync(request=Pickup(2,0))
    yield bp.sync(request=Move(2,0))
    yield bp.sync(request=Rotate(2,0, Orientation.RIGHT))
    yield bp.sync(request=Open(2,1))
    yield bp.sync(request=Close(2,1))
    yield bp.sync(request=Open(2,1))
    yield bp.sync(request=Move(2,1))


@bp.thread
def scenario_2():
    yield bp.sync(request=Move(1,0))
    yield bp.sync(request=Pickup(2,0))
    yield bp.sync(request=Move(2,0))
    yield bp.sync(request=Rotate(2,0, Orientation.RIGHT))
    yield bp.sync(request=Rotate(2,0, Orientation.DOWN))
    yield bp.sync(request=Drop(1,0))
    yield bp.sync(request=Rotate(2,0, Orientation.RIGHT))
    yield bp.sync(request=Open(2,1))
    yield bp.sync(request=Move(2,1))

@bp.thread
def scenario_3():
    yield bp.sync(request=Move(1,0))
    yield bp.sync(request=Pickup(2,0))
    yield bp.sync(request=Move(2,0))
    yield bp.sync(request=Rotate(2,0, Orientation.RIGHT))
    yield bp.sync(request=Open(2,1))
    yield bp.sync(request=Move(2,1))
    yield bp.sync(request=Move(2,2))

    yield bp.sync(request=Rotate(2,2, Orientation.DOWN))
    yield bp.sync(request=Rotate(2,2, Orientation.LEFT))
    yield bp.sync(request=Drop(2,1))

    yield bp.sync(request=Rotate(2,2, Orientation.DOWN))

    yield bp.sync(request=Move(1,2))
    yield bp.sync(request=Move(0,2))


@bp.thread
def scenario_4():
    yield bp.sync(request=Move(1,0))
    yield bp.sync(request=Pickup(2,0))
    yield bp.sync(request=Move(2,0))
    yield bp.sync(request=Rotate(2,0, Orientation.RIGHT))
    yield bp.sync(request=Open(2,1))
    yield bp.sync(request=Move(2,1))
    yield bp.sync(request=Move(2,2))

    yield bp.sync(request=Rotate(2,2, Orientation.DOWN))

    yield bp.sync(request=Move(1,2))
    yield bp.sync(request=Move(0,2))



# function to initialize the b-program with the defined b-threads
def init_bprogram():
    walls_extra_locations = [(0, 1), (1,1)]
    goals_location = [(0, COLS-1)]
    key_loc = (2,0)
    door_loc = (2,1)

    initial_orientation = Orientation.UP
    key_bthread=[
                 key(*key_loc), 
                 key_drop_pickup_alternate(), 
                 key_picked_up(*key_loc), 
                 key_pickup_only(*key_loc), 
                 key_pickup_if_infront(*key_loc, initial_orientation)
                ]
    door_bthread=[
                    door(*door_loc), 
                  door_at(*door_loc), 
                  door_alternate_open_close(*door_loc), 
                  door_open_if_infront(*door_loc, initial_orientation),
                  door_open_with_key(*door_loc)
                ]
    
    map_bthread= [
                    limit_steps(),
                   move_forward_only(initial_orientation),
                   rotate_90_deg_only(initial_orientation),
                   ]
    
    additional_bthreads = [
                    # random_agent(initial_orientation),
                #    request_move(6),
                #    request_open(5),
                #    request_close(7),
                # scenario_1(),
                # scenario_2(),
                # scenario_3(),
                scenario_4(),

    ]


    return bp.BProgram(bthreads=
                       [start(0,0), ] +
                                door_bthread +
                                key_bthread + 
                                map_bthread +
                                # additional_bthreads +
                                [goal(i,j) for (i, j) in goals_location] +
                                [wall(i, j) for (i, j) in walls_extra_locations] +
                                [wall(-1, j) for j in range(COLS)] +
                                [wall(ROWS, j) for j in range(COLS)] +
                                [wall(i, -1) for i in range(ROWS)] +
                                [wall(i, COLS) for i in range(ROWS)],
                    #    event_selection_strategy=bp.SimpleEventSelectionStrategy(),
                       event_selection_strategy=bp.PriorityBasedEventSelectionStrategy(),
                       listener=bp.PrintBProgramRunnerListener())

bprogram = init_bprogram()
bprogram.run()



# defining the observation space for the environment based on the current_location variable of the agent b-thread
class DoorKeyObservationSpace(BPObservationSpace):
    def __init__(self, dim):
        super().__init__([dim], np.int64, None)
    def bp_state_to_gym_space(self, bthreads_states):
        agent_bthread_statement = [x for x in bthreads_states if "current_location" in x.get("locals", {})][0]
        current_location = agent_bthread_statement["locals"]["current_location"]
        return np.asarray([current_location[0]*COLS + current_location[1]], dtype=self.dtype)


# # initialize environment with the defined b-program generator, observation space, and reward function
# env = BPEnv(bprogram_generator=init_bprogram,
#             action_list=agent_actions,  # all program events are considered as possible actions for the agent
#             observation_space=FrozenLakeObservationSpace(ROWS*COLS),
#             reward_function=lambda rewards: sum(filter(None, rewards)))

# # reset environment and print initial state
# state, _ = env.reset()
# print(state)
# terminated = False
# while not terminated:  # loop until the environment (b-program) terminates
#     action_id = env.action_space.sample()  # sample an action
#     state, reward, terminated, _, info = env.step(action_id)  # take a step with the sampled action
#     print(agent_actions[action_id].name, state, reward, terminated, info)
# print("finished sampling")

# # importing stable_baselines3 and initializing a PPO model
# from stable_baselines3 import PPO
# model = PPO("MlpPolicy", env, verbose=1)
# model.learn(total_timesteps=100000, progress_bar=True)

# # running the environment again with the trained model
# state, _ = env.reset()
# print(state)
# terminated = False
# while not terminated:
#     action_id, _states = model.predict(state)
#     state, reward, terminated, _, info = env.step(action_id)
#     print(agent_actions[action_id].name, state, reward, terminated, info)

