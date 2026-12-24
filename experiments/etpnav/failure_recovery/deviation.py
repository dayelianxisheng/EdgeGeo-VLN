"""Observe ETPNav's actual MOVE commands. No score or action can be returned to the policy."""
import gzip
import inspect
import json
import math
from pathlib import Path
import textwrap

import torch

from edgegeo.methods.persistent_deviation import balanced_loss, partition, smooth, threshold
from experiments.etpnav.failure_recovery.paired import prepare_pairs


def watch_rollout(native):
    source = textwrap.dedent(inspect.getsource(native))
    for site, before, hook in [
        ("outputs = self.envs.step(env_actions)", True,
         "self.observe(stepk, cur_vp, nav_inputs, nav_outs, a_t, env_actions)"),
        ("observations, _, dones, infos = [list(x) for x in zip(*outputs)]", False,
         "self.finished(dones)")]:
        if source.count(site) != 1 or native.__closure__:
            raise RuntimeError("Unexpected ETPNav rollout")
        indent = source.split(site)[0].splitlines()[-1]
        source = source.replace(site, ("\n"+indent).join([hook, site] if before else [site, hook]))
    ns = {}
    exec(compile(source, "<ETPNav + read-only observer>", "exec"), native.__globals__, ns)
    return ns[native.__name__]


def save(path, data, append=False):
    with path.open("a" if append else "x") as f:
        print(json.dumps(data, allow_nan=False), file=f)


def train_data(root):
    dataset = Path(root)/"data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx/train/train_bertidx.json.gz"
    with gzip.open(dataset, "rt") as f:
        episodes = json.load(f)["episodes"]
    return partition(episodes)


class Observer:
    def _initialize_policy(self, *args, **kwargs):
        iteration = super()._initialize_policy(*args, **kwargs)
        self.traces = {}
        self.collecting = self.training_branch
        self.calibrating = False
        if not self.training_branch:
            self.cut = torch.load(str(self.weights), map_location="cpu")["threshold"]
            if not self.plan.get("smoke") and (self.cut is None or not math.isfinite(self.cut)):
                raise ValueError("Missing calibration threshold")
        return iteration

    def observe(self, step, current, inputs, outputs, actions, commands):
        for i, ep in enumerate(self.envs.current_episodes()):
            key = str(ep.episode_id)
            if step == 0:
                if key in self.traces:
                    raise RuntimeError("Episode already active")
                self.traces[key] = dict(hidden=None, logits=[], moves=[])
            record = self.traces[key]
            command = commands[i]["action"]
            if command["act"] == 0:
                continue
            j = int(actions[i])
            ids = inputs["gmap_vp_ids"][i]
            if command["act"] != 4 or j <= 0 or ids[j] != command["ghost_vp"]:
                raise RuntimeError("Expected the native MOVE proposal")
            with torch.set_grad_enabled(self.collecting):
                logit, record["hidden"] = self.branch(
                    outputs["gmap_embeds"][i], outputs["global_logits"][i],
                    ids.index(current[i]), j, record["hidden"])
            record["logits"].append(logit)
            record["moves"].append(dict(step=step+1, native=ids[j]))
            self.counts["judged_moves"] += 1

    def finished(self, dones):
        if not any(dones):
            return
        for i, ep in enumerate(self.envs.current_episodes()):
            if not dones[i]:
                continue
            key = str(ep.episode_id)
            record = self.traces.pop(key)
            scores = [float(x.detach()) for x in record["logits"]]
            means = smooth(scores)
            if not all(math.isfinite(x) for x in scores):
                raise ValueError("Non-finite deviation score")
            row = dict(episode=key, moves=record["moves"], margins=scores, smoothed=means,
                       maximum=max(means, default=None))
            if self.collecting:
                if not self.training_branch or key not in self.fit:
                    raise ValueError("Only fit trajectories may receive labels")
                labels = self.envs.call_at(i, "finished_labels",
                    {"episode": key, "reference": self.gt_data[key]["locations"]})
                if len(labels) != len(scores):
                    raise RuntimeError("Atomic and high-level sequences do not match")
                self.examples.extend(zip(record["logits"], [v["lost"] for v in labels]))
                row.update(labels=labels, update=self.update_number)
                save(self.output/"supervision.jsonl", row, True)
            elif self.calibrating:
                if key in self.maxima or key not in self.heldout:
                    raise ValueError("Invalid calibration episode")
                self.maxima[key] = row["maximum"]
                save(self.output/"calibration_scores.jsonl", row, True)
            else:
                row.update(threshold=self.cut, first_alarm=next(
                    (m["step"] for m,z in zip(row["moves"], means) if self.cut is not None and z > self.cut), None))
                save(self.output/"decisions.jsonl", row, True)
            self.counts["completed"] += 1

    def set_subset(self, ids, env):
        self.config.defrost()
        self.config.ENV_NAME = env
        self.config.TASK_CONFIG.DATASET.EPISODES_ALLOWED = sorted(ids, key=int)
        self.config.freeze()
        obs = self._init_envs()
        if sum(self.envs.number_of_episodes) != len(ids):
            raise RuntimeError("Dataset filter was not applied")
        return obs

    def calibrate(self):
        self.collecting, self.calibrating = False, True
        self.branch.eval()
        self.stat_eps, self.maxima = {}, {}
        self.set_subset(self.heldout, "VLNCEDaggerEnv")
        with torch.no_grad():
            while len(self.stat_eps) < len(self.heldout):
                previous = len(self.stat_eps)
                self.rollout("eval")
                if len(self.stat_eps) == previous:
                    raise ValueError("Calibration iterator stalled")
                print("calibration", len(self.stat_eps), "/", len(self.heldout), flush=True)
                if self.plan.get("smoke"):
                    break
        self.envs.close()
        successes = [str(i) for i,m in self.stat_eps.items() if m["success"]]
        if set(map(str, self.stat_eps)) != self.maxima.keys() or self.traces:
            raise RuntimeError("Incomplete calibration traces")
        if not self.plan.get("smoke") and self.maxima.keys() != self.heldout:
            raise RuntimeError("Incomplete calibration coverage")
        alpha = self.options["alpha"]
        cut = threshold([self.maxima[i] for i in successes], alpha) if successes else None
        if cut is None and not self.plan.get("smoke"):
            raise RuntimeError("No finite calibration threshold")
        save(self.output/"calibration.json", dict(alpha=alpha, threshold=cut, successful=successes,
             maxima=self.maxima, episodes=len(self.maxima), updates=0, training_samples=0))
        return cut

    def train(self):
        self._set_config()
        data = train_data(self.plan["upstream"])
        save(self.output/"partition.json", data)
        self.fit, self.heldout = set(data["fit"]), set(data["calibration"])
        obs, acts = self.set_subset(self.fit, "EdgeGeoDeviationTrainEnv")
        self._initialize_policy(self.config, True, observation_space=obs, action_space=acts)
        prepare_pairs(self)
        params = list(self.branch.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.options["lr"])
        settings = self.plan["settings"]
        updates = settings["iterations"]
        for step in range(1, updates+1):
            self.update_number = step
            self.examples.clear()
            self.stat_eps = {}
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                self.rollout("eval")
            ids = list(map(str, self.stat_eps))
            if len(ids) != settings["envs"] or not self.examples or self.traces:
                raise RuntimeError("Incomplete training batch")
            logits, labels = zip(*self.examples)
            loss = balanced_loss(logits, labels)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            if not (0 < float(norm) < math.inf and torch.isfinite(loss)):
                raise RuntimeError("Invalid detector gradients")
            if any(p.requires_grad or p.grad is not None for model in
                   (self.policy, self.waypoint_predictor) for p in model.parameters()):
                raise RuntimeError("Frozen models changed")
            lr = self.options["lr"] * min(1., step/max(1, settings["warmup"]))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.step()
            row = dict(update=step, episodes=ids, rollouts=step*len(ids), supervised=len(labels),
                       lost=sum(labels), grad_norm=float(norm), loss=float(loss.detach()), lr=lr,
                       failed=sum(int(not v["success"]) for v in self.stat_eps.values()),
                       peak_mib=torch.cuda.max_memory_allocated()/2**20)
            save(self.output/"updates.jsonl", row, True)
            print(json.dumps(row), flush=True)
            if step % 50 == 0 or step == updates:
                cut = None
                if step == updates:
                    self.envs.close()
                    cut = self.calibrate()
                path = self.output/("recovery.step%d.pt" % step)
                torch.save(dict(format=self.branch_format, policy_sha256=self.plan["policy_sha256"],
                           variant=self.options, updates=step, smoke=self.plan.get("smoke", False),
                           branch=self.branch.state_dict(), threshold=cut), str(path.with_suffix(".tmp")))
                path.with_suffix(".tmp").replace(path)
        self.actual_rollouts = updates*settings["envs"]
