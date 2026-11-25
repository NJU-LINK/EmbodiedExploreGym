# Adapted from UnrealZoo/unrealzoo-gym for EmbodiedExploreGym.
# Modified for benchmark scene registration, runtime isolation, and release packaging.
# See gym_unrealcv/LICENSE for the upstream license.
"""Register the eleven UnrealZoo scenes used by EmbodiedExploreBench."""
from gym.envs.registration import register
__version__ = "0.1.0"
SCENES = ['CommandCenter', 'DowntownWest', 'ForestGasStation', 'Hospital', 'Hotel_Corridor', 'IndustrialArea', 'ModularBuilding', 'Museum', 'PostSoviet_Village', 'UniversityClassroom', 'supermarket']
for scene in SCENES:
    register(id=f"UnrealTrack-{scene}-MixedColor-v0", entry_point="gym_unrealcv.envs:Track",
             kwargs={"env_file": f"Track/{scene}.json", "action_type": "Mixed",
                     "observation_type": "Color", "reset_type": 0}, max_episode_steps=500)
