import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from edgegeo.methods.persistent_deviation import (
    DeviationJudge, balanced_loss, label_moves, partition, smooth, threshold)
from experiments.etpnav.failure_recovery.deviation import Observer, watch_rollout
from scripts.deviation_report import operating_point, traces_by_id


class TestDeviation(unittest.TestCase):
    def test_persistent_atomic_lookahead(self):
        # Turn repetitions count towards offsets. Endpoints near STOP use the current location.
        positions = [[3.]]*16
        for i in (3,6,9):
            positions[i] = [2.]
        labels = lambda p: label_moves([0], p, lambda q:q[0])[0]
        self.assertEqual(labels(positions)["lost"], 0)
        self.assertEqual(labels(positions[:9])["future"], [])
        self.assertEqual(labels(positions[:9])["lost"], 1)
        positions[3] = [2.1]
        self.assertEqual(labels(positions[:13])["lost"], 1)
        positions[0] = [2.]
        self.assertEqual(labels(positions)["lost"], 0)
        with self.assertRaises(ValueError):
            label_moves([0], positions, lambda x:float("inf"))

    def test_route_partition(self):
        rows = [dict(episode_id=f"{s}_{k}_{i}", scene_id=s, trajectory_id=k)
                for s in ("a","b") for k in range(20) for i in range(3)]
        rows.append(dict(episode_id="c_0_0", scene_id="c", trajectory_id=0))
        parts = partition(rows)
        self.assertIn("c_0_0", parts["fit"])
        self.assertEqual(parts, partition(rows[::-1]))
        a,b = [{k[:-2] for k in ids} for ids in parts.values()]
        self.assertFalse(a & b)
        self.assertEqual(len(a|b), 41)

    def test_conformal(self):
        self.assertEqual(smooth([1,2,3,7]), [1,1.5,2,4])
        self.assertIsNone(threshold(list(range(8)),.1))
        self.assertEqual(threshold(list(range(19)),.1), 17)
        self.assertEqual(threshold([None]+list(range(18)),.1), 16)

    def test_metrics_include_stop_and_strict_ties(self):
        ref = {i:dict(success=i%2) for i in range(4)}
        traces = {i:dict(smoothed=v) for i,v in enumerate(([2.,4.],[1.],[],[6.]))}
        report = operating_point(traces, ref, 1.)
        self.assertEqual([report[k] for k in ("tp","fp","tn","fn")], [1]*4)
        with self.assertRaises(ValueError):
            operating_point({}, ref, 1.)

    def test_frozen_inputs_history_and_gradient(self):
        head = DeviationJudge(width=3)
        x = torch.randn(4,3,requires_grad=True)
        raw = torch.tensor([1.,-math.inf,3.,2.], requires_grad=True)
        y, state = head(x,raw,1,2,None)
        state.retain_grad()
        y2, _ = head(x,raw,1,2,state)
        balanced_loss([y,y2],[0,1]).backward()
        self.assertIsNone(x.grad)
        self.assertIsNone(raw.grad)
        self.assertTrue(state.grad.abs().sum()>0)
        self.assertTrue(head.memory.weight_ih.grad.abs().sum()>0)
        self.assertTrue(torch.isfinite(balanced_loss([y],[0])))

    def test_observer_retains_native_action_and_immediate_stop(self):
        with TemporaryDirectory() as out:
            agent = Observer()
            agent.output = Path(out)
            agent.branch = DeviationJudge(width=3)
            agent.traces, agent.counts = {}, dict(judged_moves=0,completed=0)
            agent.collecting = agent.calibrating = False
            agent.cut = -1e6
            agent.envs = SimpleNamespace(current_episodes=lambda:[SimpleNamespace(episode_id=7)])
            cmd = [{"action":dict(act=4,ghost_vp="g")}]
            x = {"gmap_embeds":torch.randn(1,3,3),"global_logits":torch.tensor([[1.,-math.inf,3.]])}
            agent.observe(0,["a"],{"gmap_vp_ids":[[None,"a","g"]]},x,[2],cmd)
            self.assertEqual(cmd[0]["action"]["ghost_vp"], "g")
            agent.observe(1,[],{}, {},[],[{"action":dict(act=0)}])
            agent.finished([True])
            agent.envs.current_episodes=lambda:[SimpleNamespace(episode_id=8)]
            agent.observe(0,[],{}, {},[],[{"action":dict(act=0)}])
            agent.finished([True])
            r = traces_by_id(agent.output/"decisions.jsonl")
            self.assertEqual(r["7"]["first_alarm"],1)
            self.assertIsNone(r["8"]["first_alarm"])
            self.assertEqual(agent.traces,{})

    def test_guard_native_revision(self):
        with self.assertRaises(RuntimeError):
            watch_rollout(partition)
