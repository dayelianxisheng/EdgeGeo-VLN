"""Integration with ETP-R1's native topological planner and Habitat trainer."""

from collections import deque
import json
import os
from pathlib import Path
import types
from weakref import WeakKeyDictionary

import torch

from ..dune3d import AnalyticBoxFeatures, Dune3D
from ..fusion import EdgeGeometryResidual, LinearGeometryResidual
from ..geometry import DepthFrame, SEGMENTS, describe_edge, describe_single_corridor
from ..progress import ClauseProgress, InstructionClauses


class EdgeRuntime:
    """Record only past observations of the rollout's own graph instance."""

    def __init__(self, trainer, dune, history, stride, corridor_only, splitter=None, trace_path=None,
                 describe=describe_edge):
        self.trainer = trainer
        self.dune = dune
        self.history = history
        self.corridor_only = corridor_only
        self.stride = stride
        self.describe = describe
        self.frames = WeakKeyDictionary()
        self.pending = None
        self.context = []
        self.splitter = splitter
        self.trace_path = trace_path
        self.pending_clauses = None
        self.clauses = WeakKeyDictionary()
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

    def capture_language(self, ids, masks):
        self.pending_clauses = []
        for row, valid in zip(ids.tolist(), masks.tolist()):
            length = sum(valid)
            if valid != [True] * length + [False] * (len(row) - length):
                raise ValueError("Expected right-padded instruction tokens")
            tokens = tuple(row[:length])
            self.pending_clauses.append((tokens, self.splitter.split(tokens)))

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
            heading = heading_from_quaternion(orientations[i])
            frame = DepthFrame(
                depths[i], positions[i], heading,
                self.sensor_position, self.hfov, self.min_depth, self.max_depth,
                self.normalized, self.stride,
            )
            window = self.frames.setdefault(graph, deque(maxlen=self.history))
            history = tuple(window)
            window.append(frame)
            self.context.append((current, frame, history, positions[i], heading))
        if self.pending_clauses is not None:
            if len(self.pending_clauses) != len(self.trainer.gmaps):
                raise RuntimeError("Instruction and topology batches differ")
            self.clauses.update(zip(self.trainer.gmaps, self.pending_clauses))
            self.pending_clauses = None

    def residual(self, branch, inputs):
        output = inputs['gmap_img_fts']
        legal = inputs['gmap_masks'] & ~inputs['gmap_visited_masks']
        if len(self.context) != output.size(0):
            raise RuntimeError('geometry context missing for current navigation batch')
        batches = []
        for i, (current, frame, history, position, heading) in enumerate(self.context):
            graph = self.trainer.gmaps[i]
            words = inputs["txt_embeds"][i]
            language_mask = inputs["txt_masks"][i].bool()
            log_prior = None
            if self.splitter is not None:
                instructions, clauses = self.clauses[graph]
                log_prior, probability = branch.progress(
                    graph, graph.node_embeds[current], words, clauses, position, heading,
                )
            indices, tokens, masks = [], [], []
            with torch.cuda.amp.autocast(enabled=False):
                for j in legal[i].nonzero(as_tuple=False).flatten().tolist():
                    ghost = inputs['gmap_vp_ids'][i][j]
                    if ghost not in graph.ghost_fronts or current not in graph.ghost_fronts[ghost]:
                        continue
                    _, front = graph.front_to_ghost_dist(ghost)
                    if front != current:
                        continue
                    geometry, valid = self.describe(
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
            nodes, tokens = output[i].index_select(0, index), torch.stack(tokens)
            delta, weights = branch(nodes, words, language_mask, tokens, mask, log_prior)
            if self.trace_path is not None:
                _, full_weights = branch(nodes, words, language_mask, tokens, mask)
                self.record(i, current, graph, indices, inputs, instructions, clauses,
                            probability, weights, full_weights)
            batches.append(output[i].index_add(0, index, delta.to(output.dtype)))
            self.counts['candidate_edges'] += len(indices)
            self.counts['observed_edges'] += int(mask.any(dim=-1).any(dim=-1).sum())
            self.counts['historical_segments'] += int(mask[:, 1].sum())
            self.counts['history_only_segments'] += int((mask[:, 1] & ~mask[:, 0]).sum())
        self.counts['calls'] += 1
        if self.counts['calls'] <= 2 or self.counts['calls'] % 100 == 0:
            print('EdgeGeo geometry', self.counts, flush=True)
        return torch.stack(batches)

    def record(self, row, current, graph, indices, inputs, tokens, clauses, probability, weights, full_weights):
        tokenizer = self.splitter.tokenizer
        trace = {
            "episode_id": str(self.trainer.envs.current_episodes()[row].episode_id),
            "step": int(graph.node_stepId[current]),
            "clauses": [tokenizer.decode([tokens[i] for i in clause]) for clause in clauses],
            "current_clause_probability": probability.tolist(),
            "candidates": [inputs["gmap_vp_ids"][row][index] for index in indices],
            "near_middle_far": weights[:, :SEGMENTS].tolist(),
            "full_instruction_near_middle_far": full_weights[:, :SEGMENTS].tolist(),
        }
        with self.trace_path.open("a") as log:
            log.write(json.dumps(trace, allow_nan=False) + "\n")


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


def attach(trainer, geometry, dune_state, trace_path=None):
    net = trainer.policy.net
    device = next(net.parameters()).device
    analytic = geometry.get("ablation") == "analytic"
    if analytic:
        agent = trainer.config.TASK_CONFIG.SIMULATOR.AGENT_0
        half_extents = (agent.RADIUS, agent.RADIUS, agent.HEIGHT / 2)
    else:
        half_extents = dune_state["half_extents"].tolist()
    single = geometry.get("layout") == "single"
    with torch.random.fork_rng(devices=[], enabled=single):
        dune = (AnalyticBoxFeatures(half_extents) if analytic else Dune3D(half_extents)).to(device)
    if dune_state is not None:
        if analytic and not torch.allclose(dune_state["half_extents"].to(device), dune.half_extents,
                                           atol=1e-5, rtol=0):
            raise ValueError("Analytic checkpoint footprint differs from the Habitat agent")
        dune.load_state_dict(dune_state, strict=True)
    fusion = LinearGeometryResidual if geometry.get("ablation") == "linear" else EdgeGeometryResidual
    branch = fusion(nav_size=net.vln_bert.config.hidden_size).to(device)
    splitter = None
    if geometry.get("query", "full") == "progress":
        from transformers import AutoTokenizer

        tokenizer_root = Path(os.environ["EDGEGEO_ETP_R1_ROOT"]) / "bert_config" / "xlm-roberta-base"
        splitter = InstructionClauses(AutoTokenizer.from_pretrained(str(tokenizer_root), local_files_only=True))
        branch.progress = ClauseProgress(net.vln_bert.config.hidden_size).to(device)
    net.edgegeo_dune = dune
    net.edgegeo_fusion = branch
    runtime = EdgeRuntime(trainer, dune, geometry["history"], geometry["depth_stride"],
                          geometry["sampling"] == "corridor", splitter, trace_path,
                          describe_single_corridor if single else describe_edge)
    trainer.edgegeo_runtime = runtime
    native_graph = trainer._nav_gmap_variable
    native_forward = net.forward

    def build(_self, cur_vp, cur_pos, cur_ori, task_type):
        result = native_graph(cur_vp, cur_pos, cur_ori, task_type)
        runtime.update(cur_vp, cur_pos, cur_ori)
        return result

    def forward(_self, *values, **kwargs):
        mode = kwargs.get("mode")
        if mode == "language" and splitter is not None:
            runtime.capture_language(kwargs["txt_ids"], kwargs["txt_masks"])
        elif mode == "waypoint":
            runtime.capture(kwargs["observations"])
        elif mode == "navigation":
            kwargs["gmap_img_fts"] = runtime.residual(branch, kwargs)
        return native_forward(*values, **kwargs)

    net.forward = types.MethodType(forward, net)
    trainer._nav_gmap_variable = types.MethodType(build, trainer)
    print(f"EdgeGeo sampling={geometry['sampling']} history={geometry['history']} "
          f"depth_stride={geometry['depth_stride']}", flush=True)
    return dune, branch
