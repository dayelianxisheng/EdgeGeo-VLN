"""Imported only in the pinned ETPNav training environment."""
from habitat_baselines.common.baseline_registry import baseline_registry
from vlnce_baselines.common.environments import VLNCEDaggerEnv


@baseline_registry.register_env(name="EdgeGeoPairedTrainEnv")
class PairedTrainEnv(VLNCEDaggerEnv):
    """Advance the actual training iterator once per pair. No teleport at inference."""
    repeat = False

    def reset(self):
        if not self.repeat:
            result = super().reset()
            self.repeat = True
            return result
        env = self.habitat_env
        iterator = env.episode_iterator
        try:
            env.episode_iterator = iter([env.current_episode])
            return super().reset()
        finally:
            env.episode_iterator = iterator
            self.repeat = False
