# Reference trajectories

Recorded by `tests/record_reference.py` on 2026-12-17, Slurm job 25635135, cluster env `BPM`
(Python 3.11.9, torch 2.0.1, SB3 2.0.0, gymnasium 0.28.1, minigrid 2.3.0, bppy 1.0.2 + hand-added `BProgram.super_step`).

Source: the old cluster working copy `~/BPMiniGrid/Minigrid_BP_implementation`, the code that produced the paper runs.
It was chosen as canonical over GitHub main (73fc416). Main's recordings differ in every BP path:
- strategy observation channels were constant in main: `bp_strategies.py` imported a different `ExternalEvent` class than `bp_gym.py` sends
- main's BP-implemented DoorKey/Unlock envs diverge from real MiniGrid on the drop action (cluster copy: 180/180 episodes equivalent)
- `MAX_BTHREAD_VALUE` is 10 here (b-thread state depth 12), 3 in main (depth 5)

The same recordings reproduce bit-for-bit on Windows (local `bpm` env).
`custom_strats` (strategies without b-thread state) raises in the original code; the test checks it still raises.
