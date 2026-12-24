"""Test the independent ETPNav recovery variants without Habitat."""
import unittest
from types import SimpleNamespace

import torch

from edgegeo.experiments.catalog import resolve
from edgegeo.methods.recovery_options import (METHODS, PAIRED, RouteState, grouped_logits,
                                              make_head)
from experiments.etpnav.failure_recovery.paired import (PairedBatch, prefer_retry,
                                                       prepare_pairs)


class Graph:
    def __init__(self):
        self.node_pos = {"A": [0., 0., 0.], "B": [1., 0., 0.], "C": [2., 0., 0.]}
        self.ghost_aug_pos = {"g%d" % i: [float(i), 0., 0.] for i in range(1, 6)}
        self.ghost_fronts = dict(g1=["A"], g2=["B"], g3=["A"], g4=["B"], g5=["C"])
        self.shortest_dist = {"A": {"A": 0.}, "B": {"A": 1., "B": 0.},
                              "C": {"A": 2., "B": 1., "C": 0.}}

    def front_to_ghost_dist(self, g):
        return 1., self.ghost_fronts[g][-1]


class OptionsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.graph = Graph()
        self.ids = [None, "A", "B", "g2", "g3", "g4"]
        self.raw = torch.tensor([0., -torch.inf, -torch.inf, 3., 1., 2.])
        self.x = torch.randn(8, 768, requires_grad=True)

    def first(self, method):
        head = make_head(resolve("failure_recovery/" + method, "train")["variant"])
        state = RouteState()
        args = state, self.graph, "A", [None, "A", "g1", "g3"], self.raw[[0,1,3,4]], self.x, 0
        self.assertIsNone(head.score(*args))
        head.remember(*args, 2)
        return head, state

    def second(self, head, state):
        return head.score(state, self.graph, "B", self.ids, self.raw, self.x, 1)

    def test_variants_gradient_stop_and_action_spaces(self):
        for method in sorted(METHODS):
            with self.subTest(method=method):
                head, state = self.first(method)
                d = self.second(head, state)
                self.assertEqual(d.indices, [4,5] if method in ("repair","handoff") else [4])
                self.assertEqual(d.choose(.5), 3)
                self.assertEqual(d.paired, method in PAIRED)
                self.assertEqual(d.diagnostics["arrival_error_m"], 0.)
                (-d.logits.log_softmax(0)[1]).backward()
                self.assertIsNone(self.x.grad)
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in head.parameters()
                                       if p.grad is not None), 0)
                raw = self.raw.clone()
                raw[0] = 100
                self.assertIsNone(head.score(state, self.graph, "B", self.ids, raw, self.x, 1))

    def test_verified_anchor_fallback_and_localization(self):
        for miss in (False, True):
            head, state = self.first("anchor")
            if miss:
                state.expected = (9.,0.,0.)
            self.second(head, state)
            head.remember(state, self.graph, "B", self.ids, self.raw, self.x, 1, 3)
            ids = [None, "A","B","C","g3","g4","g5"]
            raw = torch.tensor([0.,-torch.inf,-torch.inf,-torch.inf,1.,2.,3.])
            d = head.score(state, self.graph, "C", ids, raw, self.x, 2)
            self.assertEqual(d.fronts, ["A"] if miss else ["B"])
        head, state = self.first("localize")
        state.expected = (4.,0.,0.)
        self.assertEqual(self.second(head, state).diagnostics["options"][0]["departure_miss_m"], 3.)

    def test_group_normalization_and_paired_gate(self):
        z = grouped_logits(torch.zeros(3), ["a","a","b"], torch.zeros(3))
        self.assertTrue(torch.allclose(z.exp(), torch.tensor([.5,.5,1.])))
        head, state = self.first("handoff")
        d = self.second(head, state)
        d.logits = torch.tensor([0., .1, .2])
        self.assertEqual(d.choose(.5), 5)
        self.assertEqual(d.choose(.9), 3)

    def test_belief_is_episode_local(self):
        head, state = self.first("belief")
        self.raw[4] = 2.5
        d = self.second(head, state)
        self.assertAlmostEqual(d.diagnostics["options"][0]["filtered_change"], .45)
        self.assertFalse(RouteState().evidence)

    def test_matched_replay_changes_once_and_rejects_pose_mismatch(self):
        head, state = self.first("counterplay")
        d = self.second(head, state)
        pair = PairedBatch()
        def act(ep, ori):
            return pair.act(ep, 0, self.graph, "B", ori, self.ids, self.raw, d, 3)
        for ep in ("x", "y"):
            self.assertEqual(act(ep, [0]), 3)
        pair.factual = False
        self.assertEqual(act("x", [0]), 4)
        self.assertEqual(act("x", [0]), 3)
        self.assertEqual(act("y", [1]), 3)
        self.assertEqual(pair.rejected, {"y"})
        self.assertEqual(set(pair.changed), {"x"})
        self.assertEqual(pair.changed["x"].shape, (2,))

    def test_train_only_and_success_precedence(self):
        with self.assertRaises(RuntimeError):
            prepare_pairs(SimpleNamespace(config=SimpleNamespace(TASK_CONFIG=SimpleNamespace(
                DATASET=SimpleNamespace(SPLIT="val_unseen"))), training_branch=True))
        failure, short, long = (dict(success=0, spl=0.), dict(success=1, spl=.9), dict(success=1, spl=.3))
        self.assertEqual(prefer_retry(failure, long), 1)
        self.assertEqual(prefer_retry(failure, failure), 0)
        self.assertEqual(prefer_retry(long, failure), 0)
        self.assertEqual(prefer_retry(short, long), 0)
        self.assertEqual(prefer_retry(long, short), 1)
