"""Isolated, single-GPU ETPNav recovery. Called by scripts/experiment.py."""
import argparse
from collections import Counter, defaultdict
import inspect
import math
import json
import os
from pathlib import Path
import random
import sys
import textwrap
from weakref import WeakKeyDictionary

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from edgegeo.methods.decoupled_recovery import DECOUPLED, SplitDecision, split_loss
from edgegeo.methods.counterfactual_localize import counterfactual_loss
from experiments.etpnav.failure_recovery.triplets import collect_triplets
from edgegeo.methods.failure_recovery import RecoveryState, recovery_loss
from edgegeo.methods.recovery_options import PAIRED, RouteState, make_head
from experiments.etpnav.failure_recovery.paired import collect_pairs, prepare_pairs

from edgegeo.methods.recovery_screen import SCREENS
from experiments.etpnav.failure_recovery.screen import collect_benefits, history_label, objective

VERSION = "historical-fork-v1"


def write(path, data, append=False):
    with path.open("a" if append else "w") as stream:
        print(json.dumps(data, allow_nan=False), file=stream)


def wrap_rollout(native, terminal_labels=False):
    """Only intercept the final action. Native STOP probabilities stay bit-identical."""
    source = textwrap.dedent(inspect.getsource(native))
    if terminal_labels:
        # Only train-split greedy runs use this hook. Terminal labels arrive after motion.
        feedback = "feedback = 'sample'"
        done = 'observations, _, dones, infos = [list(x) for x in zip(*outputs)]'
        if source.count(feedback) != 1 or source.count(done) != 1:
            raise RuntimeError("Unrecognized train rollout")
        source = source.replace(feedback, "feedback = 'argmax'")
        pad = source.split(done)[0].splitlines()[-1]
        source = source.replace(done, done + "\n" + pad + "self.record_terminal(dones, infos)")
    site = "cpu_a_t = a_t.cpu().numpy()"
    if source.count(site) != 1 or native.__closure__:
        raise RuntimeError("Unrecognized ETPNav rollout revision")
    hook = ("a_t = self.recover(mode, stepk, cur_vp, nav_inputs, nav_outs, a_t, "
            "teacher_actions if mode == 'train' else None, cur_ori)")
    indent = source.split(site)[0].splitlines()[-1]
    namespace = {}
    exec(compile(source.replace(site, hook + "\n" + indent + site),
                 "<pinned ETPNav rollout + recovery>", "exec"), native.__globals__, namespace)
    return namespace[native.__name__]


def load_branch(path, plan, branch):
    if plan["variant"].get("method") == "moon_repair":
        if plan["phase"] != "eval":
            raise ValueError("Only frozen evaluation is supported")
        return branch.restore(path, plan)
    state = torch.load(str(path), map_location="cpu")
    if (state["format"] != VERSION or state["policy_sha256"] != plan["policy_sha256"]
            or state["variant"] != plan["variant"] or not state["updates"]):
        raise ValueError("Recovery checkpoint does not match this policy and configuration")
    if plan["variant"].get("method") in SCREENS:
        if state["updates"] != (1 if plan.get("smoke") else 300) or bool(state["smoke"]) != bool(plan.get("smoke")):
            raise ValueError("Wrong screen budget")
        branch.import_frozen(plan["frozen_manifest"],plan)
        for key,v in branch.named_parameters():
            if not v.requires_grad and not torch.equal(v.detach().cpu(),state["branch"][key]):
                raise ValueError("Unexpected update to frozen parameter "+key)
    elif "method" in plan["variant"] and not plan.get("smoke") and state["updates"] != 500:
        raise ValueError("Formal recovery evaluation requires update 500")
    if state["smoke"] and not plan.get("smoke"):
        raise ValueError("Smoke weights cannot be used for formal evaluation")
    branch.load_state_dict(state["branch"], strict=True)
    if not all(torch.isfinite(p).all() for p in branch.parameters()):
        raise ValueError("Invalid recovery weights")
    return state["updates"]


class RecoveryMixin:
    def _initialize_policy(self, *args, **kwargs):
        iteration = super()._initialize_policy(*args, **kwargs)
        if iteration != 12000:
            raise RuntimeError("Official ETPNav policy was not loaded")
        self.policy.requires_grad_(False).eval()
        self.waypoint_predictor.requires_grad_(False).eval()
        self.optimizer = None
        with torch.random.fork_rng(devices=[]):
            self.branch = make_head(self.options).to(self.device)
        self.branch.train(self.training_branch)
        if self.training_branch and self.options.get("method") in SCREENS:
            self.branch.import_frozen(self.plan["frozen_manifest"],self.plan)
        if not self.training_branch:
            print("Restored recovery update", load_branch(self.weights, self.plan, self.branch))
        self.states = WeakKeyDictionary()
        self.counts = Counter()
        self.examples = []
        return iteration

    def record_terminal(self, dones, infos):
        if not self.training_branch or self.config.TASK_CONFIG.DATASET.SPLIT != "train":
            raise RuntimeError("No terminal supervision outside train")
        if not any(dones):
            return
        episodes = self.envs.current_episodes()
        for i, done in enumerate(dones):
            if done:
                ep = str(episodes[i].episode_id)
                distance = float(infos[i]["position"]["distance"][-1])
                if ep in self.failed or not math.isfinite(distance):
                    raise RuntimeError("Invalid terminal outcome")
                self.failed[ep] = int(distance > 3.)

    def recover(self, mode, step, current, inputs, outputs, actions, teachers, orientations=None):
        if step == self.max_len - 1:  # forced termination, regardless of MOVE logits
            return actions
        training = mode == "train"
        pair = getattr(self, "pair", None)
        state_type = RouteState if "method" in self.options else RecoveryState
        result = actions.clone()
        eps = self.envs.current_episodes()
        for i, graph in enumerate(self.gmaps):
            episode = str(eps[i].episode_id)
            if step == 0 and pair is None:
                self.rollout_ids.append(episode)
            state = self.states.setdefault(graph, state_type())
            ids = inputs["gmap_vp_ids"][i]
            raw = outputs["global_logits"][i]
            embeddings = outputs["gmap_embeds"][i]
            actual = int(actions[i])
            if pair is not None:
                decision = self.branch.score(state, graph, current[i], ids, raw, embeddings, step) if actual > 0 else None
                selected = pair.act(episode, step, graph, current[i], orientations[i], ids, raw, decision, actual)
                result[i] = selected
                self.branch.remember(state, graph, current[i], ids, raw, embeddings, step, selected)
                continue
            if actual <= 0 and not training:
                continue
            self.counts["decisions"] += 1
            decision = self.branch.score(state, graph, current[i], ids, raw, embeddings, step)
            if decision is not None:
                self.counts["eligible"] += 1
                if training:
                    target = decision.target(int(teachers[i]))
                    if self.options.get("method") in SCREENS:
                        history_label(self,i,graph,ids,decision,int(teachers[i]))
                    elif isinstance(decision, SplitDecision):
                        self.examples.append((episode, decision, target))
                        if target:
                            self.counts["expert_alternatives"] += 1
                    elif target is not None:
                        self.examples.append((decision.logits, target))
                        self.counts["historical_targets" if target else "keep_targets"] += 1
                else:
                    if actual != decision.keep:
                        raise RuntimeError("Unexpected non-greedy native evaluation")
                    selected = decision.choose(self.options["threshold"]) if not state.interventions else actual
                    if selected != actual:
                        self.counts["interventions"] += 1
                        state.interventions += 1
                        result[i] = selected
                    write(self.output / "decisions.jsonl", dict(
                        episode=episode, step=step + 1, current=current[i], native=ids[actual],
                        alternatives=[ids[j] for j in decision.indices], fronts=decision.fronts,
                        **(decision.trace() if isinstance(decision, SplitDecision) else
                           {"pairwise_retry_probabilities": decision.logits[1:].sigmoid().tolist()}
                           if getattr(decision, "paired", False) else
                           {"probabilities_keep_first": decision.logits.softmax(0).tolist()}),
                        diagnostics=getattr(decision, "diagnostics", {}),
                        executed=ids[selected], changed=selected != actual), True)
                    actual = selected
            self.branch.remember(state, graph, current[i], ids, raw, embeddings, step, actual)
        return result

    def train(self):
        # Keep the upstream mixed teacher / sampled-policy trajectories.
        # Only the head learns. Labels never enter the online feature builder.
        self._set_config()
        obs, acts = self._init_envs()
        self._initialize_policy(self.config, True, observation_space=obs, action_space=acts)
        screen = self.options.get("method") in SCREENS
        benefit = self.options.get("method") == "moon_keep"
        params = [p for p in self.branch.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.options["lr"])
        settings = self.plan["settings"]
        self.logs = defaultdict(list)
        updates = settings["iterations"]
        split = self.options.get("method") in DECOUPLED
        paired = benefit or self.options.get("method") in PAIRED
        triplet = self.options.get("method") == "localize_split"
        if paired or triplet:
            prepare_pairs(self)
        step = attempts = 0
        while step < updates:
            attempts += 1
            before = self.counts.copy()
            self.examples.clear()
            self.loss = 0.
            self.rollout_ids.clear()
            optimizer.zero_grad(set_to_none=True)
            if benefit:
                collect_benefits(self,write)
            elif screen or split:
                self.failed = {}
                self.rollout("train", 1., 0.)
                if len(self.failed) != settings["envs"] or set(self.rollout_ids) != self.failed.keys():
                    raise RuntimeError("Terminal labels did not match the active batch")
            elif triplet:
                collect_triplets(self, write)
            elif paired:
                collect_pairs(self, write)
            else:
                self.rollout("train", 1., self.options["teacher_ratio"])
            if len(self.rollout_ids) != settings["envs"]:
                raise RuntimeError("Incomplete training rollout batch")
            if (screen or paired or triplet) and not self.examples:
                if attempts - step > max(5, updates // 5):
                    raise RuntimeError("Too many unmatched batches, check pairs.jsonl")
                continue
            step += 1
            if screen:
                loss = objective(self.examples,self.options["method"])
            elif split:
                loss, details = split_loss(self.examples, self.failed)
            elif triplet:
                loss, details = counterfactual_loss(self.examples, self.failed, self.probes)
            else:
                loss = recovery_loss(self.examples)
            loss.backward()
            if split or triplet:
                detector_params = list(self.branch.detector.parameters()) + list(self.branch.risk_head.parameters())
                dn = torch.nn.utils.clip_grad_norm_(detector_params, 1.)
                rn = torch.nn.utils.clip_grad_norm_(self.branch.ranker.parameters(), 1.)
                details.update(detector_grad=float(dn), ranker_grad=float(rn))
                fn = 0.
                if triplet:
                    fn = float(torch.nn.utils.clip_grad_norm_(self.branch.locator.parameters(), 1.))
                    details["locator_grad"] = fn
                norm = torch.as_tensor(math.hypot(math.hypot(float(dn), float(rn)), fn))
            else:
                norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm) or norm.item() == 0:
                raise RuntimeError("Missing or non-finite recovery gradient")
            if screen and any(p.grad is not None for p in self.branch.parameters() if not p.requires_grad):
                raise RuntimeError("Unexpected frozen module gradient")
            if any(p.grad is not None for p in self.policy.parameters()):
                raise RuntimeError("Unexpected policy gradient")
            group = optimizer.param_groups[0]
            group["lr"] = self.options["lr"] * min(1., step / max(settings["warmup"], 1))
            optimizer.step()
            row = dict(update=step, loss=loss.item(), grad_norm=norm.item(), lr=group["lr"],
                       episodes=self.rollout_ids, rollouts=step * settings["envs"],
                       supervised=len(self.examples), counts=self.counts - before,
                       peak_mib=torch.cuda.max_memory_allocated() / 2**20)
            if screen:
                row.update(rollouts=attempts*settings["envs"]*(2 if benefit else 1),
                           trainable_parameters=sum(p.numel() for p in params))
            if split or triplet:
                row.update(details, terminal_failure=self.failed)
            if triplet:
                row.update(triplet_batches=attempts, rollouts=3 * attempts * settings["envs"])
            if paired:
                row.update(pair_batches=attempts, rollouts=2 * attempts * settings["envs"])
            write(self.output / "updates.jsonl", row, True)
            print(json.dumps(row), flush=True)
            if step % 50 == 0 or step == updates:
                path = self.output / ("recovery.step%d.pt" % step)
                state = dict(format=VERSION, policy_sha256=self.plan["policy_sha256"],
                             variant=self.options, updates=step, smoke=self.plan.get("smoke", False),
                             branch=self.branch.state_dict())
                torch.save(state, str(path.with_suffix(".tmp")))
                path.with_suffix(".tmp").replace(path)
        self.actual_rollouts = attempts * settings["envs"] * (3 if triplet else 2 if paired else 1)
        self.envs.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root, output = Path(plan["upstream"]), Path(plan["output"])
    opts, settings = plan["variant"], plan["settings"]
    control = opts.get("sampling") == "baseline"
    training = plan["phase"] == "train"
    if training and control or (args.checkpoint and (control or training)):
        raise ValueError("Invalid baseline/adapter combination")
    if not training and not control and not args.checkpoint and not args.check_config:
        raise ValueError("Missing trained recovery checkpoint")
    os.chdir(root)
    sys.path.insert(0, str(root))
    import run as native
    import numpy as np
    from vlnce_baselines.ss_trainer_ETP import RLTrainer
    from vlnce_baselines.config.default import get_config

    cfg = get_config("run_r2r/iter_train.yaml")
    cfg.defrost()
    cfg.local_rank = 0
    cfg.GPU_NUMBERS = 1
    cfg.TORCH_GPU_IDS = [0]
    cfg.SIMULATOR_GPU_IDS = [0]
    cfg.NUM_ENVIRONMENTS = settings["envs"]
    cfg.TASK_CONFIG.SEED = settings["seed"]
    cfg.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING = True
    cfg.IL.back_algo = "control"
    cfg.IL.load_from_ckpt = True
    cfg.IL.ckpt_to_load = str(root / plan["policy"])
    cfg.IL.batch_size = settings["envs"]
    cfg.EVAL.CKPT_PATH_DIR = cfg.IL.ckpt_to_load
    cfg.VIDEO_OPTION = []
    cfg.RESULTS_DIR = str(output / "result")
    cfg.CHECKPOINT_FOLDER = str(output / "checkpoints")
    cfg.TENSORBOARD_DIR = str(output / "tb")
    if training:
        if cfg.TASK_CONFIG.DATASET.SPLIT != "train" or settings["split"] != "train":
            raise ValueError("Training split mismatch")
        cfg.IL.iters = settings["iterations"]
        triplet = opts.get("method") == "localize_split"
        if triplet or opts.get("method") in PAIRED or opts.get("method") == "moon_keep":
            from experiments.etpnav.failure_recovery import replay_env  # register train-only env
            cfg.ENV_NAME = "EdgeGeoTripletTrainEnv" if triplet else "EdgeGeoPairedTrainEnv"
        if triplet or opts.get("method") in PAIRED or opts.get("method") in DECOUPLED or opts.get("method") == "moon_detector" or opts.get("method") in SCREENS:
            cfg.TASK_CONFIG.TASK.MEASUREMENTS = ["POSITION", "STEPS_TAKEN", "COLLISIONS"]
            actions = cfg.TASK_CONFIG.TASK.POSSIBLE_ACTIONS
            if "HIGHTOLOW" in actions:
                actions[actions.index("HIGHTOLOW")] = "HIGHTOLOWEVAL"
    else:
        cfg.EVAL.SPLIT = settings["split"]
        cfg.EVAL.EPISODE_COUNT = settings["episodes"]
        cfg.EVAL.SAVE_RESULTS = True
    cfg.freeze()
    if native.baseline_registry.get_trainer(cfg.TRAINER_NAME) is not RLTrainer:
        raise RuntimeError("Wrong ETPNav trainer")
    trainer_type = RLTrainer
    if opts.get("method") == "moon_detector":
        from experiments.etpnav.failure_recovery.deviation import Observer, watch_rollout
        if training:
            from experiments.etpnav.failure_recovery import deviation_env  # register only for fit
        class JudgeTrainer(Observer, RecoveryMixin, RLTrainer):
            branch_format = VERSION
            rollout = watch_rollout(RLTrainer.rollout)
        trainer_type = JudgeTrainer
    elif not control:
        class RecoveryTrainer(RecoveryMixin, RLTrainer):
            rollout = wrap_rollout(RLTrainer.rollout, training and opts.get("method") in DECOUPLED+("moon_history","moon_fork"))
        trainer_type = RecoveryTrainer
    if args.check_config:
        if opts.get("method") in SCREENS and not args.checkpoint:
            make_head(opts).import_frozen(plan["frozen_manifest"],plan)
        if args.checkpoint:
            load_branch(args.checkpoint, plan, make_head(opts))
        print("ETPNav config OK", trainer_type.__name__, cfg.IL.ckpt_to_load)
        return
    for directory in (cfg.RESULTS_DIR, cfg.CHECKPOINT_FOLDER, cfg.TENSORBOARD_DIR):
        Path(directory).mkdir(parents=True, exist_ok=True)
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    trainer = trainer_type(cfg)
    trainer.plan, trainer.options, trainer.output = plan, opts, output
    trainer.training_branch, trainer.weights, trainer.rollout_ids = training, args.checkpoint, []
    if training:
        trainer.train()
    else:
        trainer.eval()
    summary = dict(iterations=settings.get("iterations", 0),
                   episodes=trainer.actual_rollouts if training else len(trainer.stat_eps),
                   trainable_parameters=sum(p.numel() for p in trainer.branch.parameters() if p.requires_grad) if training else 0,
                   counts=dict(getattr(trainer, "counts", {})), control=control,
                   peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    print(json.dumps(summary))
    write(output / "recovery.json", summary)


if __name__ == "__main__":
    main()
