# BPRL: Behavioral Programming Reinforcement Learning

**BPRL** integrates **Behavioral Programming (BP)** with Reinforcement Learning (RL) by enriching agent observations with **BP-observations**—structured representations of the current states of b-threads. This project allows the DRL agent to leverage procedural knowledge, and to implement strategies defined in a BP model during training and evaluation.
---
## 🚀 Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🎓 Running Experiments

All training scripts and configurations live under the `train` directory.

### PPO Experiments

- **Directory**: `train/ppo_training/`  
- **Default Config**: `train/configurations/ppo_configuration.py`  
- **Run**:

  ```bash
  python train/ppo_training/train_agent.py
  ```

- **To customize**: edit the configuration inside `train/ppo_training/run_ppo_configs`, then:

  ```bash
  python train/ppo_training/run_ppo_configs.py
  ```
- This was used for training on a Slurm server, so you will need to adjust for your own needs if necessary.

- A2C experiments are structured the same way but in `a2c_training` folder.

---

## 🧩 BP-Enhanced MiniGrid

BP-Implementation of MiniGrid environments is in `minigrid_implementation/`:

- **`component_bthreads/`**  
  Houses individual b-threads (implementing the behvaiors of doors, keys, etc.) that encapsulate discrete game logic.
- **`bp_minigrid_environments.py`**  
  Composes and instantiates MiniGrid environments by combining the relevant b-threads.
