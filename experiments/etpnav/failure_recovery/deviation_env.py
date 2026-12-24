"""Only the training workers record atomic positions, including turns and collisions."""
from habitat_baselines.common.baseline_registry import baseline_registry
from vlnce_baselines.common.environments import VLNCEDaggerEnv
from edgegeo.methods.persistent_deviation import label_moves


@baseline_registry.register_env(name="EdgeGeoDeviationTrainEnv")
class DeviationTrainEnv(VLNCEDaggerEnv):
    def reset(self):
        result = super().reset()
        self.positions = [self._env.sim.get_agent_state().position.tolist()]
        self.starts = []
        return result

    def wrap_act(self, act, vis_info):
        result = super().wrap_act(act, vis_info)
        self.positions.append(self._env.sim.get_agent_state().position.tolist())
        return result

    def step(self, action, vis_info, *args, **kwargs):
        if action["act"] == 4:
            self.starts.append(len(self.positions)-1)
        return super().step(action, vis_info, *args, **kwargs)

    def finished_labels(self, episode, reference):
        if not self._env.episode_over or str(self._env.current_episode.episode_id) != episode:
            raise RuntimeError("Only a finished training episode may be labelled")
        # Do not pass the episode: Habitat caches the goal path by episode.
        return label_moves(self.starts, self.positions,
                           lambda pos: self._env.sim.geodesic_distance(pos, reference))
