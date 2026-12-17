"""Load artifacts saved under the pre-reorg module names.

SB3 model zips pickle class paths such as
`minigrid_implementation.bp_minigrid_feature_extractor.BPMinigridFeatureExtractor`.
Call `install_legacy_module_aliases()` before `PPO.load(...)` on an old model.
"""
import importlib
import sys

LEGACY_MODULES = {
    "minigrid_implementation.utilities": "bpminigrid.common",
    "minigrid_implementation.minigrid_constants": "bpminigrid.constants",
    "minigrid_implementation.minigrid_events": "bpminigrid.bp.events",
    "minigrid_implementation.custome_ess": "bpminigrid.bp.ess",
    "minigrid_implementation.bp_wrapper_minigrid": "bpminigrid.bp.program_wrapper",
    "minigrid_implementation.component_bthreads.agent_bthreads": "bpminigrid.bthreads.agent",
    "minigrid_implementation.component_bthreads.door_bthreads": "bpminigrid.bthreads.door",
    "minigrid_implementation.component_bthreads.key_bthreads": "bpminigrid.bthreads.key",
    "minigrid_implementation.component_bthreads.map_bthreads": "bpminigrid.bthreads.map",
    "minigrid_implementation.component_bthreads.object_bthreads": "bpminigrid.bthreads.object",
    "minigrid_implementation.minigrid_bp_environments.bp_minigrid_base_env": "bpminigrid.envs.base",
    "minigrid_implementation.minigrid_bp_environments.utils": "bpminigrid.envs.programs",
    "minigrid_implementation.minigrid_bp_environments.bp_minigrid_environments": "bpminigrid.envs.minigrid_bp",
    "minigrid_implementation.environment_initilization": "bpminigrid.envs.factory",
    "minigrid_implementation.bp_minigrid_feature_extractor": "bpminigrid.features.extractors",
    "feature_extractors.minigrid_features_extractor": "bpminigrid.features.minigrid_cnn",
    "minigrid_bpgym_previous_version.bp_gym": "bpminigrid.bp.bp_gym",
    "minigrid_bpgym_previous_version.bp_strategies": "bpminigrid.bp.strategies",
    "minigrid_bpgym_previous_version.bp_wrapper": "bpminigrid.bp.strategy_runner",
    "minigrid_bpgym_previous_version.bp_events": "bpminigrid.bp.strategy_events",
    "minigrid_bpgym_previous_version.observation_inference": "bpminigrid.bp.observation_inference",
    "minigrid_bpstrats_gym.bp_gym": "bpminigrid.bp.bp_gym",
    "minigrid_bpstrats_gym.bp_strategies": "bpminigrid.bp.strategies",
    "minigrid_bpstrats_gym.bp_wrapper": "bpminigrid.bp.strategy_runner",
    "minigrid_bpstrats_gym.bp_events": "bpminigrid.bp.strategy_events",
    "minigrid_bp_strategies.observation_inference": "bpminigrid.bp.observation_inference",
}


def install_legacy_module_aliases() -> None:
    """Register old module names in sys.modules so pickled references resolve."""
    for old, new in LEGACY_MODULES.items():
        if old in sys.modules:
            continue
        parts = old.split(".")
        for i in range(1, len(parts)):  # parent packages as empty namespaces
            parent = ".".join(parts[:i])
            if parent not in sys.modules:
                sys.modules[parent] = importlib.util.module_from_spec(importlib.machinery.ModuleSpec(parent, None, is_package=True))
        sys.modules[old] = importlib.import_module(new)
