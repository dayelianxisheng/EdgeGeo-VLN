"""Online DAgger and closed-loop evaluation using the native ETP-R1 trainer."""

import hashlib
import json
import math
import os
import subprocess
import time
import types

import torch

from ..components.geometry import FEATURE_SIZE, SEGMENTS, SOURCES
from ..io import load_weights, write_json
from ..methods import attach, is_move
from ..methods.local_global import LocalGlobalReadout
from ..components.ige import IGE, POINT_DIM, MAX_POINTS


def validate_checkpoint(checkpoint, settings, sampling):
    if checkpoint is None:
        return
    if settings.get("policy_sha256") and checkpoint.get("policy_sha256") != settings["policy_sha256"]:
        raise ValueError("Unverified or different policy SHA256. Use the legacy CLI for unpinned archives.")
    if checkpoint.get("task", settings["task"]) != settings["task"]:
        raise ValueError("Adapter checkpoint and task differ")
    if checkpoint.get("arm") != sampling:
        raise ValueError("Adapter checkpoint and sampling mode differ")
    if checkpoint.get("geometry_query", "full") != settings["geometry"].get("query", "full"):
        raise ValueError("Adapter checkpoint and geometry query mode differ")
    if checkpoint.get("geometry_layout", "segments") != settings["geometry"].get("layout", "segments"):
        raise ValueError("Adapter checkpoint and corridor layout differ")
    if checkpoint.get("geometry_ablation", "none") != settings["geometry"].get("ablation", "none"):
        raise ValueError("Adapter checkpoint and geometry ablation differ")


class AuditedAdamW(torch.optim.AdamW):
    """Expose actual updates on the PyTorch version used by ETP-R1."""

    def step(self, closure=None):
        loss = super().step(closure)
        self.after_update(self)
        return loss


def geometry_counts(runtime):
    return {name: int(value) for name, value in runtime.counts.items()}


def apply_allocator_limit():
    cap = os.environ.get("EDGEGEO_GPU_CAP_MIB")
    if cap is None:
        return
    used = int(subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
    ], text=True).strip())
    external = max(0, used * 2**20 - torch.cuda.memory_reserved(0))
    allowance = (int(cap) - 1024) * 2**20 - external
    if allowance <= 0:
        raise RuntimeError("Insufficient GPU allocation for the requested EdgeGeo cap")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., allowance / total), 0)


def parameters(encoder, branch):
    return [(f"dune.{key}", p) for key, p in encoder.named_parameters() if p.requires_grad] + [
        (f"fusion.{key}", p) for key, p in branch.named_parameters()
    ]


def track_episode(trainer, state):
    reset = trainer.envs.reset

    def reset_episode():
        observations = reset()
        state["episodes"] = [str(episode.episode_id) for episode in trainer.envs.current_episodes()]
        state["episode"] = state["episodes"][0]
        return observations

    trainer.envs.reset = reset_episode


def train(trainer, args, settings):
    native_init = trainer._initialize_policy
    native_interval = trainer._train_interval
    resume = load_weights(args.resume) if args.resume else None
    start = int(resume["iteration"]) if resume is not None else 0
    if resume is not None and (not 0 < start < settings["train"]["iterations"]):
        raise ValueError("resume checkpoint must precede the final iteration")
    validate_checkpoint(resume, settings, args.sampling)
    prior_rollouts = (args.prior_rollouts if args.prior_rollouts is not None else
                      (resume.get("rollouts") if resume is not None else 0))
    if resume is not None and (prior_rollouts is None or prior_rollouts < 1):
        raise ValueError("For legacy checkpoints, pass the recorded --prior-rollouts count")
    initial_dune_state = None
    if resume is None and args.dune_checkpoint is not None:
        initial_dune_state = load_weights(args.dune_checkpoint)["model"]
    state = {"updates": start, "rollouts": prior_rollouts,
             "unique_episodes": set(resume.get("unique_episode_ids", [])) if resume else set()}
    steps = args.output / "updates.jsonl"

    def init(config, load_from_ckpt, observation_space, action_space):
        apply_allocator_limit()
        native_init(config, load_from_ckpt, observation_space, action_space)
        trainer.policy.requires_grad_(False)
        tensors = list(trainer.policy.parameters()) + list(trainer.policy.buffers())
        frozen_versions = [(tensor, tensor._version) for tensor in tensors]
        encoder, branch = attach(trainer, settings["geometry"], initial_dune_state if resume is None else resume["dune"])
        track_episode(trainer, state)
        move_only = is_move(settings["geometry"])
        encoder.requires_grad_(not move_only)
        branch.requires_grad_(True)
        named = parameters(encoder, branch)
        trainable_ids = {id(param) for _, param in named}
        assert trainable_ids == {id(param) for param in trainer.policy.parameters() if param.requires_grad}
        native_train_mode = trainer.policy.train

        with torch.no_grad():
            device = encoder.half_extents.device
            tokens = torch.ones((2, SOURCES, SEGMENTS, FEATURE_SIZE), device=device)
            nodes = torch.randn((2, trainer.policy.net.vln_bert.config.hidden_size), device=device)
            words = nodes[:1]
            valid = torch.ones((2, SOURCES, SEGMENTS), dtype=torch.bool, device=device)
            if settings["geometry"].get("layout") == "single":
                valid.zero_()
                valid[:, 0, 0] = True
            if isinstance(branch, LocalGlobalReadout):
                bank = tokens.new_ones((2, MAX_POINTS, POINT_DIM+1)) if branch.arm in IGE else None
                local, task = branch(tokens.new_ones((2, branch.size)), nodes, words,
                                     torch.ones(1, dtype=torch.bool, device=device), bank)
                assert not local.ne(0).any() and not task.ne(0).any(), "nonzero initial MOVE head"
            elif move_only:
                initial_scores = branch(torch.ones((2, FEATURE_SIZE + 1), device=device))
                assert not initial_scores.any(), "zero-init adapter changed MOVE scores"
            else:
                delta, _ = branch(nodes, words, torch.ones(1, dtype=torch.bool, device=device), tokens, valid)
                assert torch.equal(nodes + delta, nodes), "zero-init adapter changed candidate features"


        def train_mode(mode=True):
            native_train_mode(False)
            encoder.train(mode)
            branch.train(mode)
            return trainer.policy

        trainer.policy.train = train_mode
        # Match AdamW grouping for weights, including the DUNE MLP and excluding LayerNorm.
        regularized = {id(module.weight) for model in (encoder, branch)
                       for module in model.modules() if isinstance(module, torch.nn.Linear)}
        decay = [value for _, value in named if id(value) in regularized]
        no_decay = [value for _, value in named if id(value) not in regularized]
        trainer.optimizer = AuditedAdamW(
            [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
            lr=settings["train"]["lr"],
        )
        trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(
            trainer.optimizer, lambda step: min(1.0, step / settings["train"]["warmup"]) if settings["train"]["warmup"] else 1.0,
        )
        if resume is not None:
            branch.load_state_dict(resume["fusion"])
            trainer.optimizer.load_state_dict(resume["optimizer"])
            trainer.scheduler.load_state_dict(resume["scheduler"])
            if trainer.scheduler.last_epoch != start:
                raise ValueError("scheduler position does not match the saved iteration")
            print(f"Resume from {args.resume} at iteration {start}, {prior_rollouts} prior rollouts, "
                  f"new rollout batch size {settings['envs']}", flush=True)
        initial = {key: param.detach().clone() for key, param in named}
        attributes = {}
        if settings["geometry"].get("layout") == "single":
            for prefix in ("dune.", "fusion."):
                digest = hashlib.sha256()
                for key, value in initial.items():
                    if key.startswith(prefix):
                        digest.update(key.encode())
                        digest.update(value.cpu().numpy().tobytes())
                attributes[prefix] = digest.hexdigest()
            write_json(args.output / "initial_parameters.sha256.json", attributes)
        state["start"] = time.monotonic()
        state["last_step"] = state["start"]
        trainable = {prefix: sum(value.numel() for key, value in named if key.startswith(prefix))
                     for prefix in ("dune.", "fusion.")}
        print("EdgeGeo optimizer trainable_params", sum(trainable.values()), flush=True)

        def after_update(optimizer):
            assert len(state["episodes"]) == settings["envs"], state["episodes"]
            state["updates"] += 1
            state["rollouts"] += len(state["episodes"])
            state["unique_episodes"].update(state["episodes"])
            now = time.monotonic()
            loss = float(trainer.loss.detach())
            assert math.isfinite(loss)
            row = {"update": state["updates"], "episode_id": state["episode"], "loss": loss,
                   "episode_ids": state["episodes"], "rollouts": state["rollouts"],
                   "seconds": now - state["last_step"], "lr": optimizer.param_groups[0]["lr"]}
            state["last_step"] = now
            show_update = state["updates"] <= 2 or state["updates"] % 10 == 0
            if show_update or attributes:
                row["dune_grad_l1"] = sum(float(value.grad.detach().abs().sum())
                                          for value in encoder.parameters() if value.grad is not None)
                if attributes:
                    row["fusion_grad_l1"] = sum(float(value.grad.detach().abs().sum())
                                                for value in branch.parameters() if value.grad is not None)
                    if isinstance(branch, LocalGlobalReadout):
                        row.update(branch.gradients())
                    elif move_only:
                        grad = branch.output.weight.grad
                        row["map_gradient"] = float(grad[0, -1]) if grad is not None else 0.0
                    row["environment_count"] = len(state["episodes"])
                    row["gradient_accumulation"] = 1
                if hasattr(branch, "progress"):
                    row["progress_grad_l1"] = sum(float(value.grad.detach().abs().sum())
                                                  for value in branch.progress.parameters() if value.grad is not None)
                if settings["train"]["iterations"] == 2 and state["updates"] == 2 and trainable["dune."]:
                    assert row["dune_grad_l1"] > 0, "DUNE encoder did not receive a gradient"
                if show_update:
                    print("EdgeGeo update", json.dumps(row), flush=True)
            with steps.open("a") as file:
                file.write(json.dumps(row) + "\n")

        trainer.optimizer.after_update = after_update

        def save(iteration):
            assert all(tensor._version == version for tensor, version in frozen_versions), "base policy mutated"
            assert state["updates"] == iteration, "AMP skipped one or more optimizer updates"
            state["changed"] = {
                prefix: sum(int((param.detach() != initial[key]).count_nonzero())
                            for key, param in named if key.startswith(prefix))
                for prefix in ("dune.", "fusion.")
            }
            assert all(value > 0 for prefix, value in state["changed"].items()
                       if trainable[prefix]), state["changed"]
            stats = geometry_counts(trainer.edgegeo_runtime)
            assert stats["sampled_points"] > 0
            assert stats["outside_samples"] > 0 if args.sampling == "view" else stats["outside_samples"] == 0
            checkpoint = args.output / f"adapter.step{iteration}.pt"
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"arm": args.sampling, "task": settings["task"], "iteration": iteration,
                        "policy_sha256": settings.get("policy_sha256"),
                        "geometry_query": settings["geometry"].get("query", "full"),
                        "geometry_layout": settings["geometry"].get("layout", "segments"),
                        "geometry_ablation": settings["geometry"].get("ablation", "none"),
                        "rollouts": state["rollouts"], "dune": encoder.state_dict(),
                        "unique_episode_ids": sorted(state["unique_episodes"]),
                        "fusion": branch.state_dict(), "optimizer": trainer.optimizer.state_dict(),
                        "scheduler": trainer.scheduler.state_dict(), "scaler": trainer.scaler.state_dict()},
                       temporary)
            temporary.replace(checkpoint)
            report = {"status": "complete" if iteration == settings["train"]["iterations"] else "running",
                      "iteration": iteration, "optimizer_updates": state["updates"],
                      "envs": settings["envs"], "rollouts": state["rollouts"],
                      "unique_episodes": len(state["unique_episodes"]),
                      "gradient_accumulation": 1, "trainable_parameters": trainable,
                      "resume_iteration": start, "prior_rollouts": prior_rollouts,
                      "changed_elements": state["changed"], "geometry": stats,
                      "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                      "seconds_since_init": time.monotonic() - state["start"],
                      "checkpoint": str(checkpoint)}
            write_json(args.output / "status.json", report)

        trainer.save_checkpoint = save
        return start

    trainer._initialize_policy = init
    if resume is not None:
        def first_interval(*values):
            trainer.scaler.load_state_dict(resume["scaler"])
            trainer._train_interval = native_interval
            return native_interval(*values)

        trainer._train_interval = first_interval
    trainer.train()
    trainer.envs.close()


def evaluate(trainer, args, ids, settings):
    native_init = trainer._initialize_policy
    state = {}
    trainer.get_ckpt_id = types.MethodType(lambda self, path: 0, trainer)

    def init(config, load_from_ckpt, observation_space, action_space):
        apply_allocator_limit()
        native_init(config, load_from_ckpt, observation_space, action_space)
        if args.sampling != "baseline":
            checkpoint = load_weights(args.checkpoint)
            validate_checkpoint(checkpoint, settings, args.sampling)
            trace_path = args.output / "clause_geometry.jsonl" if args.trace_geometry else None
            _, branch = attach(trainer, settings["geometry"], checkpoint["dune"], trace_path)
            branch.load_state_dict(checkpoint["fusion"])
        trainer.policy.requires_grad_(False)
        trainer.policy.eval()
        track_episode(trainer, state)
        net = trainer.policy.net
        forward = net.forward

        def traced(*values, **kwargs):
            output = forward(*values, **kwargs)
            if kwargs.get("mode") == "navigation":
                if "edgegeo_components" in output:
                    episodes = trainer.envs.current_episodes()
                    components = output["edgegeo_components"]
                    if len(components) != len(episodes):
                        raise RuntimeError("Planner batch and active episodes differ")
                    with (args.output / "planner.jsonl").open("a") as file:
                        for i, (indices, local, task) in enumerate(components):
                            ids = kwargs["gmap_vp_ids"][i]
                            raw = output["global_logits"][i].detach().float()
                            base, choice = int(raw.argmax()), int(output["edgegeo_move_choice"][i])
                            scores = torch.stack((raw[indices + 1], local, task), dim=1).tolist()
                            moves = [{"id": ids[j + 1], "raw": r, "local": l, "global": g,
                                       "adjusted": r + l + g}
                                      for j, (r, l, g) in zip(indices.tolist(), scores)]
                            direct = moves
                            if "edgegeo_direct_indices" in output:
                                observed = set(output["edgegeo_direct_indices"][i])
                                direct, indirect = [], []
                                for j, item in zip(indices.tolist(), moves):
                                    (direct if j in observed else indirect).append(item)
                            record = {"episode_id": str(episodes[i].episode_id),
                                      "native": ids[base] if base else "STOP",
                                      "choice": ids[choice] if choice else "STOP", "direct": direct}
                            if "edgegeo_direct_indices" in output:
                                record["indirect"] = indirect
                            if "ige_swap" in output and output["ige_swap"][i] is not None:
                                j, probe = output["ige_swap"][i]
                                record["swap_id"] = str(episodes[j].episode_id)
                                record["swap_local"] = probe.tolist()
                            file.write(json.dumps(record, allow_nan=False) + "\n")
                    return output
                logits = output["global_logits"][0]
                adjusted = output.get("edgegeo_move_choice")
                choice = int(logits.argmax() if adjusted is None else adjusted[0])
                candidates = kwargs["gmap_vp_ids"][0]
                action = candidates[choice] if choice else "STOP"
                with (args.output / "planner.jsonl").open("a") as file:
                    file.write(json.dumps({"episode_id": state["episode"], "choice": action}) + "\n")
            return output

        net.forward = traced
        return 0

    trainer._initialize_policy = init
    trainer.eval()
    result, = (args.output / "results").glob("stats_ep_ckpt_0_*.json")
    rows = json.loads(result.read_text())
    if ids is not None and set(rows) != set(ids):
        raise RuntimeError(f"Expected {len(ids)} requested episode IDs and received {len(rows)}")
    if args.episodes is not None and len(rows) != args.episodes:
        raise RuntimeError(f"Expected {args.episodes} episodes and received {len(rows)}")
    assert all(math.isfinite(value) for row in rows.values() for value in row.values())
    print("EdgeGeo evaluated", len(rows), result, flush=True)
    write_json(args.output / "status.json", {"status": "complete", "episodes": len(rows),
                                             "result_json": str(result)})
