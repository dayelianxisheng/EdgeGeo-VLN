"""Frozen R1 and DUNE3D, with a shared linear MOVE readout."""

import inspect
import os
import textwrap
import types
from weakref import WeakKeyDictionary

import numpy as np
import torch
from torch import nn

from ..adapters.etp_r1 import EdgeRuntime
from ..components.dune3d import Dune3D
from ..components.ige import IGE, POINT_DIM, MAX_POINTS
from ..components.lg1 import LG1, POSITION, POSITION_FOV, direct_group
from .local_global import ALL_MOVES, ARMS, LocalGlobalReadout
from ..components.geometry import FEATURE_SIZE, describe_single_corridor
from .failure_recovery import FailureRecovery, RecoveryState


class MoveReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.output = nn.Linear(FEATURE_SIZE + 1, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, features):
        return self.output(features).squeeze(-1)


def proximity(endpoint, past):
    """Return closeness to the nearest past landing on the endpoint's floor."""
    if not past:
        return 0.0
    endpoint = np.asarray(endpoint)
    delta = np.asarray(past) - endpoint
    floor = np.abs(delta[:, 1]) <= 0.35
    if not floor.any():
        return 0.0
    distance = np.linalg.norm(delta[floor][:, [0, 2]], axis=1).min()
    return float(1.0 / (1.0 + distance))


def hybrid_scores(raw, adjusted, legal_move):
    """Keep the stock STOP probability when sampling training actions."""
    active = legal_move.any(dim=1)
    # Dummy values make empty rows safe through logsumexp and backward.
    original_move = raw[:, 1:].masked_fill(~legal_move, float("-inf"))
    changed_move = adjusted.masked_fill(~legal_move, float("-inf"))
    original_move = original_move.masked_fill(~active[:, None], 0.0)
    changed_move = changed_move.masked_fill(~active[:, None], 0.0)
    offset = torch.logsumexp(original_move, dim=1) - torch.logsumexp(changed_move, dim=1)
    normalized = changed_move + offset[:, None]
    return torch.cat((raw[:, :1], torch.where(legal_move, normalized, raw[:, 1:])), dim=1)


def install_rollout(trainer):
    """Plug into exact native rollout sites without mutating the upstream file."""
    native = trainer.rollout.__func__
    source = textwrap.dedent(inspect.getsource(native))
    edits = {
        "loss += F.cross_entropy(nav_logits, teacher_actions,":
            "loss += F.cross_entropy(nav_outs['edgegeo_train_logits'], teacher_actions,",
        "c = torch.distributions.Categorical(nav_probs)":
            "c = torch.distributions.Categorical(F.softmax(nav_outs['edgegeo_train_logits'], 1))",
        "a_t = nav_logits.argmax(dim=-1)":
            "a_t = nav_outs['edgegeo_move_choice']",
    }
    if native.__closure__ is not None or any(source.count(site) != 1 for site in edits):
        raise RuntimeError("Unexpected ETP-R1 rollout; verify native integration sites")
    for site, patch in edits.items():
        source = source.replace(site, patch)
    namespace = {}
    exec(compile(source, __file__ + ":rollout", "exec"), native.__globals__, namespace)
    trainer.rollout = types.MethodType(namespace[native.__name__], trainer)


def attach_move(trainer, geometry, state):
    net = trainer.policy.net
    device = next(net.parameters()).device
    with torch.random.fork_rng(devices=[]):
        dune = Dune3D(state["half_extents"].tolist()).to(device)
        arm = geometry["ablation"]
        dual = arm in ARMS
        readout = (LocalGlobalReadout(arm, net.vln_bert.config.hidden_size)
                   if dual else MoveReadout()).to(device)
    dune.load_state_dict(state)
    dune.requires_grad_(False)
    net.edgegeo_dune = dune
    net.edgegeo_fusion = readout
    use_map = geometry["ablation"] == "move-local-map"
    runtime = EdgeRuntime(trainer, dune, 0, geometry["depth_stride"], True)
    runtime.counts.update(map_supported=0, move_changes=0)
    trainer.edgegeo_runtime = runtime
    traveled = WeakKeyDictionary()
    native_graph = trainer._nav_gmap_variable
    native_forward = net.forward
    install_rollout(trainer)

    # Initialize failure recovery module - check both geometry config and environment variables
    recovery_enabled = (
        geometry.get("failure_recovery", False) or
        os.environ.get("EDGEGEO_FAILURE_RECOVERY", "0") == "1"
    )
    recovery_config = geometry.get("recovery_config", {})
    if not recovery_config and os.environ.get("EDGEGEO_FAILURE_RECOVERY", "0") == "1":
        # Read from environment variables if not in geometry config
        recovery_config = {
            "failure_threshold": int(os.environ.get("EDGEGEO_FAILURE_THRESHOLD", "3")),
            "stall_threshold": int(os.environ.get("EDGEGEO_STALL_THRESHOLD", "5")),
            "recovery_boost": float(os.environ.get("EDGEGEO_RECOVERY_BOOST", "2.0")),
        }
    recovery_module = FailureRecovery(**recovery_config).to(device) if recovery_enabled else None
    if recovery_module is not None:
        net.edgegeo_recovery = recovery_module
        runtime.counts.update(failures_detected=0, recoveries_applied=0)
    recovery_states = WeakKeyDictionary()  # Per-graph recovery states

    def build(_trainer, viewpoints, positions, orientations, task_type):
        result = native_graph(viewpoints, positions, orientations, task_type)
        runtime.update(viewpoints, positions, orientations)
        return result

    def forward(_net, *args, **kwargs):
        mode = kwargs.get("mode")
        if mode == "waypoint":
            runtime.capture(kwargs["observations"])
        out = native_forward(*args, **kwargs)
        if mode != "navigation":
            return out

        raw = out["global_logits"].float()
        legal = kwargs["gmap_masks"] & ~kwargs["gmap_visited_masks"] & torch.isfinite(raw)
        deltas = []
        components = []
        direct_indices = []
        swaps = []
        direct = torch.zeros_like(legal[:, 1:]) if arm in LG1 + IGE else None
        for i, (current, frame, _, landed, _) in enumerate(runtime.context):
            graph = trainer.gmaps[i]
            past = traveled.setdefault(graph, [])

            # Initialize recovery state for this graph if needed
            if recovery_module is not None and graph not in recovery_states:
                recovery_states[graph] = RecoveryState()
            recovery_state = recovery_states.get(graph) if recovery_module is not None else None

            indices, features = [], []
            bank = [] if arm in IGE else None
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                for j in legal[i, 1:].nonzero(as_tuple=False).flatten().tolist():
                    index = j + 1
                    ghost = kwargs["gmap_vp_ids"][i][index]
                    if ghost not in graph.ghost_fronts or current not in graph.ghost_fronts[ghost]:
                        continue
                    _, front = graph.front_to_ghost_dist(ghost)
                    if front != current:
                        continue
                    endpoint = graph.ghost_aug_pos[ghost]
                    tokens, valid = describe_single_corridor(
                        graph.node_pos[front], endpoint, frame, (), dune,
                        corridor_only=True, counts=runtime.counts, with_position=arm in (POSITION, POSITION_FOV),
                        fov_prefix=arm == POSITION_FOV, point_bank=bank, bank_arm=arm,
                    )
                    local = tokens[0, 0] * valid[0, 0]
                    history = proximity(endpoint, past) if use_map else 0.0
                    indices.append(j)
                    features.append(local if dual else torch.cat((local, local.new_tensor([history]))))
                    runtime.counts["observed_edges"] += int(valid[0, 0])
                    runtime.counts["map_supported"] += int(history > 0)
            # At this decision, only previous execution can contribute evidence.
            if use_map:
                past.append(tuple(float(value) for value in landed))
            row = raw.new_zeros(raw.size(1) - 1)
            if dual:
                idx = torch.as_tensor(indices, device=raw.device, dtype=torch.long)
                geo = torch.stack(features) if indices else raw.new_zeros((0, readout.size))
                if direct is not None:
                    direct[i, idx] = True
                if arm == ALL_MOVES:
                    # Only the local head needs a currently observable corridor.
                    # Its bias-free linear map is exactly zero on the other MOVEs.
                    if not readout.training:
                        direct_indices.append(indices)
                    all_idx = legal[i, 1:].nonzero(as_tuple=False).flatten()
                    aligned = geo.new_zeros((row.numel(), FEATURE_SIZE))
                    geo = aligned.index_copy_(0, idx, geo).index_select(0, all_idx)
                    idx = all_idx
                # indices are MOVE-relative. Graph index zero is reserved for STOP.
                nodes = out["gmap_embeds"][i].index_select(0, idx + 1)
                with torch.cuda.amp.autocast(enabled=False):
                    if arm in IGE:
                        bank = torch.stack(bank) if bank else raw.new_zeros((0, MAX_POINTS, POINT_DIM+1))
                        nodes = kwargs["gmap_img_fts"][i].index_select(0, idx + 1)
                    local, task = readout(geo, nodes, kwargs["txt_embeds"][i], kwargs["txt_masks"][i], bank)
                    if arm in IGE and not readout.training:
                        j = (i + 1) % len(runtime.context)
                        if i == j:
                            swaps.append(None)
                        else:
                            probe, _ = readout(geo, nodes, kwargs["txt_embeds"][j], kwargs["txt_masks"][j], bank)
                            swaps.append((j, probe))
                row = row.index_add(0, idx, local + task)
                if not readout.training:
                    components.append((idx, local, task))
            elif indices:
                row = row.index_add(0, torch.as_tensor(indices, device=raw.device),
                                    readout(torch.stack(features)).float())
            deltas.append(row)
            runtime.counts["candidate_edges"] += len(indices)

        adjusted = raw[:, 1:] + torch.stack(deltas)

        # Apply failure recovery adjustments if enabled
        if recovery_module is not None and recovery_states:
            for i in range(len(runtime.context)):
                graph = trainer.gmaps[i]
                recovery_state = recovery_states.get(graph)
                if recovery_state is not None:
                    # Detect failure and apply recovery
                    current, frame, _, landed, _ = runtime.context[i]
                    is_failure, failure_type = recovery_module.detect_failure(
                        recovery_state,
                        current_candidates=list(range(adjusted.size(1))),
                        position=landed
                    )
                    if is_failure:
                        runtime.counts["failures_detected"] += 1
                        recovery_state.triggered = True
                        recovery_state.recovery_count += 1
                        # Compute recovery-adjusted scores
                        # For now, apply a simple downweighting of frequently visited candidates
                        for j in range(adjusted.size(1)):
                            cand_visit_count = recovery_state.visited_candidates.get(j, 0)
                            if cand_visit_count >= recovery_module.failure_threshold:
                                # Penalize frequently visited candidates to explore alternatives
                                adjusted[i, j] = adjusted[i, j] - recovery_module.recovery_boost
                        runtime.counts["recoveries_applied"] += 1

        native_choice = raw.argmax(dim=1)
        allowed = direct_group(raw, direct) if direct is not None else legal[:, 1:]
        if adjusted.size(1):
            proposed = adjusted.masked_fill(~allowed, float("-inf")).argmax(dim=1) + 1
            choice = torch.where((native_choice == 0) | ~allowed.any(1), native_choice, proposed)
        else:
            choice = native_choice
        if readout.training:
            out["edgegeo_train_logits"] = hybrid_scores(raw, adjusted, allowed)
        if dual and not readout.training:
            out["edgegeo_components"] = components
            if arm in IGE:
                out["ige_swap"] = swaps
            if arm == ALL_MOVES:
                out["edgegeo_direct_indices"] = direct_indices
        out["edgegeo_move_choice"] = choice
        runtime.counts["calls"] += 1
        runtime.counts["move_changes"] += int((choice != native_choice).sum())
        return out

    net.forward = types.MethodType(forward, net)
    trainer._nav_gmap_variable = types.MethodType(build, trainer)
    return dune, readout
