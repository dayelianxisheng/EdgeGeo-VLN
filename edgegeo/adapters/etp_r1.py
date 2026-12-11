"""Integration with ETP-R1's native topological planner and Habitat trainer."""

from collections import deque
import types
from weakref import WeakKeyDictionary

import torch

from ..dune3d import Dune3D
from ..fusion import EdgeGeometryResidual
from ..geometry import DepthFrame, describe_edge


class EdgeRuntime:
    """Record only past observations of the rollout's own graph instance."""

    def __init__(self, trainer, dune, history, stride, corridor_only):
        self.trainer = trainer
        self.dune = dune
        self.history = history
        self.corridor_only = corridor_only
        self.stride = stride
        self.frames = WeakKeyDictionary()
        self.pending = None
        self.context = []
        simulator = trainer.config.TASK_CONFIG.SIMULATOR
        sensor = simulator.DEPTH_SENSOR
        if tuple(sensor.ORIENTATION) != (0.0, 0.0, 0.0):
            raise ValueError('EdgeGeo expects a level panorama')
        agent = simulator.AGENT_0
        expected = (agent.RADIUS, agent.RADIUS, agent.HEIGHT / 2)
        if not torch.allclose(dune.half_extents, dune.half_extents.new_tensor(expected), atol=1e-5, rtol=0):
            raise ValueError(f'DUNE checkpoint half extents must match the Habitat agent: {expected}')
        self.sensor_position = tuple(sensor.POSITION)
        self.hfov = float(sensor.HFOV)
        self.min_depth = float(sensor.MIN_DEPTH)
        self.max_depth = float(sensor.MAX_DEPTH)
        self.normalized = bool(sensor.NORMALIZE_DEPTH)
        self.counts = dict(calls=0, candidate_edges=0, observed_edges=0,
                           historical_segments=0, history_only_segments=0,
                           sampled_points=0, outside_samples=0)

    def capture(self, observations):
        names = ['depth'] + ['depth_{}'.format(30 * i) for i in range(1, 12)]
        self.pending = torch.stack([observations[name].detach()[..., 0] for name in names], 1)

    def update(self, viewpoints, positions, orientations):
        from vlnce_baselines.models.graph_utils import heading_from_quaternion

        depths, self.pending = self.pending, None
        if depths is None or len(viewpoints) != len(depths):
            raise RuntimeError('panorama and current graph batch do not align')
        self.context = []
        for i, (current, graph) in enumerate(zip(viewpoints, self.trainer.gmaps)):
            frame = DepthFrame(
                depths[i], positions[i], heading_from_quaternion(orientations[i]),
                self.sensor_position, self.hfov, self.min_depth, self.max_depth,
                self.normalized, self.stride,
            )
            window = self.frames.setdefault(graph, deque(maxlen=self.history))
            history = tuple(window)
            window.append(frame)
            self.context.append((current, frame, history))

    def residual(self, branch, inputs):
        output = inputs['gmap_img_fts']
        legal = inputs['gmap_masks'] & ~inputs['gmap_visited_masks']
        if len(self.context) != output.size(0):
            raise RuntimeError('geometry context missing for current navigation batch')
        batches = []
        for i, (current, frame, history) in enumerate(self.context):
            graph = self.trainer.gmaps[i]
            indices, tokens, masks = [], [], []
            with torch.cuda.amp.autocast(enabled=False):
                for j in legal[i].nonzero(as_tuple=False).flatten().tolist():
                    ghost = inputs['gmap_vp_ids'][i][j]
                    if ghost not in graph.ghost_fronts or current not in graph.ghost_fronts[ghost]:
                        continue
                    _, front = graph.front_to_ghost_dist(ghost)
                    if front != current:
                        continue
                    geometry, valid = describe_edge(
                        graph.node_pos[front], graph.ghost_aug_pos[ghost],
                        frame, history, self.dune,
                        corridor_only=self.corridor_only,
                        counts=self.counts if self.corridor_only is not None else None,
                    )
                    indices.append(j)
                    tokens.append(geometry)
                    masks.append(valid)
            if not indices:
                batches.append(output[i])
                continue
            index = torch.tensor(indices, dtype=torch.long, device=output.device)
            mask = torch.stack(masks)
            delta, _ = branch(
                output[i].index_select(0, index), inputs['txt_embeds'][i],
                inputs['txt_masks'][i].bool(), torch.stack(tokens), mask,
            )
            batches.append(output[i].index_add(0, index, delta.to(output.dtype)))
            self.counts['candidate_edges'] += len(indices)
            self.counts['observed_edges'] += int(mask.any(dim=-1).any(dim=-1).sum())
            self.counts['historical_segments'] += int(mask[:, 1].sum())
            self.counts['history_only_segments'] += int((mask[:, 1] & ~mask[:, 0]).sum())
        self.counts['calls'] += 1
        if self.counts['calls'] <= 2 or self.counts['calls'] % 100 == 0:
            print('EdgeGeo geometry', self.counts, flush=True)
        return torch.stack(batches)


def register_datasets():
    from habitat.core.registry import registry
    from habitat_extensions.task import RxRVLNCEDatasetV2, VLNCEDatasetV2

    def deterministic_dataset(base, name):
        if registry.get_dataset(name) is not None:
            return

        class DeterministicDataset(base):
            def __init__(self, config=None):
                allowed = None if config is None else config.EPISODES_ALLOWED
                if allowed is not None:
                    config = config.clone()
                    config.defrost()
                    config.EPISODES_ALLOWED = None
                    config.freeze()
                super().__init__(config)
                if allowed is not None:
                    ids = {str(episode_id) for episode_id in allowed}
                    self.episodes = [ep for ep in self.episodes if str(ep.episode_id) in ids]
                self.episodes.sort(key=lambda episode: str(episode.episode_id))

        registry.register_dataset(name=name)(DeterministicDataset)

    deterministic_dataset(VLNCEDatasetV2, "EdgeGeo-R2R")
    deterministic_dataset(RxRVLNCEDatasetV2, "EdgeGeo-RxR")


def attach(trainer, geometry, dune_state):
    net = trainer.policy.net
    device = next(net.parameters()).device
    half_extents = dune_state["half_extents"].tolist()
    dune = Dune3D(half_extents).to(device)
    dune.load_state_dict(dune_state, strict=True)
    branch = EdgeGeometryResidual(nav_size=net.vln_bert.config.hidden_size).to(device)
    net.edgegeo_dune = dune
    net.edgegeo_fusion = branch
    runtime = EdgeRuntime(trainer, dune, geometry["history"], geometry["depth_stride"],
                          geometry["sampling"] == "corridor")
    trainer.edgegeo_runtime = runtime
    native_graph = trainer._nav_gmap_variable
    native_forward = net.forward

    def build(_self, cur_vp, cur_pos, cur_ori, task_type):
        result = native_graph(cur_vp, cur_pos, cur_ori, task_type)
        runtime.update(cur_vp, cur_pos, cur_ori)
        return result

    def forward(_self, *values, **kwargs):
        mode = kwargs.get("mode")
        if mode == "waypoint":
            runtime.capture(kwargs["observations"])
        elif mode == "navigation":
            kwargs["gmap_img_fts"] = runtime.residual(branch, kwargs)
        return native_forward(*values, **kwargs)

    net.forward = types.MethodType(forward, net)
    trainer._nav_gmap_variable = types.MethodType(build, trainer)
    print(f"EdgeGeo sampling={geometry['sampling']} history={geometry['history']} "
          f"depth_stride={geometry['depth_stride']}", flush=True)
    return dune, branch
