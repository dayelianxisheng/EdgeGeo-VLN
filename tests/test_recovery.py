"""Historical alternatives, gradients, gate and independent ETPNav launch."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import torch

from edgegeo.experiments.catalog import resolve
from edgegeo.experiments.commands import make_plan
from edgegeo.methods.failure_recovery import FailureRecovery, RecoveryState, recovery_loss
from experiments.etpnav.failure_recovery.run import RecoveryMixin, VERSION, load_branch


class Graph:
    def __init__(self):
        self.ghost_fronts = {"g1": ["A"], "g2": ["A"], "g3": ["B"]}
        self.shortest_dist = {"B": {"A": 1.5, "B": 0.}}

    def front_to_ghost_dist(self, ghost):
        return 1., self.ghost_fronts[ghost][-1]


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.head = FailureRecovery()
        self.state, self.graph = RecoveryState(), Graph()
        self.x = torch.randn(7, 768, requires_grad=True)
        self.head.remember(self.state, self.graph, "A", [None, "A", "g1", "g2"],
                           torch.tensor([0., -torch.inf, 3., 1.]), self.x, 0, 2)
        self.ids = [None, "A", "B", "g3", "g2"]
        self.raw = torch.tensor([0., -torch.inf, -torch.inf, 2., 1., -torch.inf, -torch.inf])

    def score(self):
        return self.head.score(self.state, self.graph, "B", self.ids, self.raw, self.x, 1)

    def test_id_not_slot_and_no_backbone_gradient(self):
        self.assertEqual(list(self.state.alternatives), ["g2"])
        decision = self.score()
        self.assertEqual(decision.indices, [4])  # g2 used to occupy slot 3
        self.assertEqual(decision.choose(.5), 3)
        self.assertEqual(decision.target(4), 1)
        self.assertEqual(decision.target(3), 0)
        self.assertIsNone(decision.target(-100))
        self.assertIsNone(decision.target(0))
        optimizer = torch.optim.AdamW(self.head.parameters(), lr=.003)
        recovery_loss([(decision.logits, 1)]).backward()
        self.assertIsNone(self.x.grad)
        self.assertGreater(self.head.rank[-1].weight.grad.abs().sum().item(), 0)
        optimizer.step()
        self.assertEqual(self.score().choose(.5), 4)
        self.assertEqual(self.score().choose(1.), 3)

    def test_no_slot_repetition(self):
        for step in range(8):
            a, b = "x%d" % step, "y%d" % step
            self.graph.ghost_fronts = {a: ["B"], b: ["B"]}
            self.ids = [None, "A", "B", a, b]
            self.assertIsNone(self.score())
            self.head.remember(self.state, self.graph, "B", self.ids, self.raw, self.x, step, 3)

    def test_mask_stop_anchor_and_deleted_ghost(self):
        self.raw[0] = 5
        self.assertIsNone(self.score())
        self.raw[0], self.raw[4] = 0, -torch.inf
        self.assertIsNone(self.score())
        self.raw[4] = 1
        self.graph.ghost_fronts["g2"].append("B")
        self.assertIsNone(self.score())
        self.graph.ghost_fronts.pop("g2")
        self.assertIsNone(self.score())

    def test_one_intervention_and_episode_isolation(self):
        with TemporaryDirectory() as temp:
            runner = RecoveryMixin()
            runner.output = Path(temp)
            runner.states = {self.graph: self.state}
            runner.branch = self.head
            runner.options = {"threshold": .5}
            runner.envs = SimpleNamespace(current_episodes=lambda: [SimpleNamespace(episode_id=7)])
            runner.max_len, runner.gmaps = 15, [self.graph]
            from collections import Counter
            runner.counts = Counter()
            with torch.no_grad():
                self.head.rank[-1].bias.fill_(8.)
            def act(step):
                return runner.recover("eval", step, ["B"], {"gmap_vp_ids": [self.ids]},
                                      {"global_logits": self.raw[None], "gmap_embeds": self.x[None]},
                                      torch.tensor([3]), None).item()
            self.assertEqual(act(14), 3)
            self.assertEqual(act(2), 4)
            self.head.remember(self.state, self.graph, "A", self.ids, self.raw, self.x, 3, 3)
            self.assertEqual(act(4), 3)
            runner.gmaps = [Graph()]
            self.assertEqual(act(5), 3)
            self.assertEqual(runner.counts["interventions"], 1)

    def test_checkpoint_and_independent_entry(self):
        key = "failure_recovery/failure_recovery"
        with TemporaryDirectory() as temp:
            path = Path(temp) / "head.pt"
            plan = make_plan(resolve(key, "eval"), Path("/etpnav"), Path(temp)/"eval", checkpoint=path)
            self.assertNotIn("--geometry-ablation", plan["argv"])
            self.assertIn(str(path), plan["argv"])
            with self.assertRaises(ValueError):
                resolve("failure_recovery/baseline", "train")
            with self.assertRaises(ValueError):
                make_plan(resolve("failure_recovery/baseline", "eval"), Path("/etpnav"),
                          Path(temp)/"eval", checkpoint=path)
            train = make_plan(resolve(key, "train"), Path("/etpnav"), Path(temp)/"train")
            self.assertEqual(train["settings"]["iterations"], 500)
            self.assertEqual(train["settings"]["gradient_accumulation"], 1)
            torch.save(dict(format=VERSION, variant=plan["variant"], updates=1, smoke=True,
                            policy_sha256=plan["policy_sha256"], branch=self.head.state_dict()), path)
            with self.assertRaises(ValueError):
                load_branch(path, plan, self.head)
            plan["smoke"] = True
            other = FailureRecovery()
            self.assertEqual(load_branch(path, plan, other), 1)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(self.head.parameters(), other.parameters())))
            plan["policy_sha256"] = "mismatch"
            with self.assertRaises(ValueError):
                load_branch(path, plan, other)
