from pathlib import Path
from types import SimpleNamespace as NS
from collections import Counter
import unittest

import torch

from edgegeo.experiments.catalog import resolve
from edgegeo.methods.failure_recovery import Fork
from edgegeo.methods.recovery_options import make_head, RouteState
from edgegeo.methods.counterfactual_localize import counterfactual_loss
from experiments.etpnav.failure_recovery.triplets import ForkTrials, collect_triplets
from scripts.recovery_report import check_traces


class LocalizationTest(unittest.TestCase):
    def setUp(self):
        self.net = make_head(resolve("failure_recovery/localize_split","train")["variant"])
        self.ids = [None,"A","B","C","n","a","aa","b"]
        self.x = torch.randn(8, 768, requires_grad=True)
        self.g = NS(node_pos={"C": (0,0,0)}, shortest_dist={"C":{"A":2.,"B":1.}},
                    ghost_fronts={"a":["A"], "aa":["A"], "b":["B"],"n":["C"]},
                    ghost_aug_pos={g:(i,0,0) for i,g in enumerate(self.ids[4:])})
        self.g.front_to_ghost_dist = lambda v:(.2,self.g.ghost_fronts[v][0])
        self.s = RouteState(misses={"A":.3, "B":.1})
        for i in (5,6,7):
            g = self.ids[i]
            self.s.alternatives[g] = {self.g.ghost_fronts[g][0]: Fork(0,-1.,self.x[i].detach())}
        self.raw = torch.tensor([0.] + [float("-inf")]*3 + [4.,3.,2.,1.])

    def decision(self, step=2):
        return self.net.score(self.s,self.g,"C",self.ids,self.raw,self.x,step)

    def test_trace_fork_before_exit_and_independent_detector(self):
        self.assertIsNone(self.decision(0))
        d = self.decision()
        self.assertEqual(d.choose(.5),4)
        d.fork_values = {"A":torch.tensor(-.2), "B":torch.tensor(.1)}
        d.logits = torch.tensor([0.,.9,.8,-.3])
        d.risk = torch.tensor(.01)
        self.assertEqual(d.choose(.5),7)
        row = dict(episode="1",step=3,changed=True,native="n",executed="b",
                   diagnostics=d.diagnostics,alternatives=self.ids[5:],fronts=d.fronts,**d.trace())
        check_traces([row],{"1"},.5)
        with self.assertRaises(ValueError):
            check_traces([dict(row,executed="a")],{"1"},.5)
        self.raw[0] = 5.
        self.assertIsNone(self.decision())

    def test_gradients_and_observed_only(self):
        d = self.decision()
        d.fork_values["A"].backward()
        self.assertTrue(all(p.grad is None for p in self.net.ranker.parameters()))
        self.assertIsNone(self.net.risk_head.bias.grad)
        self.net.zero_grad(set_to_none=True)
        d = self.decision()
        d.logits.retain_grad()
        loss, log = counterfactual_loss([("7",d,None)],{"7":1},{"7":(d,{0:0,2:1})})
        self.assertEqual(log["different_fork_success"],1)
        self.assertAlmostEqual(log["fork_loss"],.5)
        loss.backward()
        self.assertEqual(d.logits.grad[2].item(),0.)
        self.assertLess(d.logits.grad[3].item(),0.)
        self.assertIsNone(self.x.grad)
        for layer in [self.net.locator.rank[-1],self.net.ranker.rank[-1],self.net.risk_head]:
            self.assertGreater(float(layer.bias.grad.abs().sum()),0.)

    def test_same_fork_mean_and_harm(self):
        d = self.decision()
        loss,log = counterfactual_loss([("8",d,None)],{"8":0},{"8":(d,{0:0,1:1})})
        self.assertAlmostEqual(log["fork_loss"],.25)
        self.assertEqual(log["two_exits_same_fork"],1)
        loss.backward()
        self.assertGreater(self.net.locator.rank[-1].bias.grad.item(),0.)

    def act(self, t, step, angle=0.):
        return t.act("7",step,self.g,"C",[angle],self.ids,self.raw,
                     self.decision() if step else None,4)

    def test_prefix_mismatch_and_no_second_intervention(self):
        t = ForkTrials()
        for k in range(3):
            self.act(t,k)
        t.start(0)
        self.act(t,0,1.)
        self.assertEqual(self.act(t,1),4)
        self.assertIn("7",t.rejected)
        t.start(1)
        self.act(t,0)
        self.assertEqual(self.act(t,1),7)
        self.assertEqual(self.act(t,2),4)

    def test_collector_train_only_and_order(self):
        tr = NS(config=NS(TASK_CONFIG=NS(DATASET=NS(SPLIT="val_unseen"))),
                training_branch=True, rollout_ids=[],counts=Counter(),examples=[],output=Path("."))
        with self.assertRaises(RuntimeError):
            collect_triplets(tr,None)
        tr.config.TASK_CONFIG.DATASET.SPLIT = "train"
        def rollout(mode):
            self.act(tr.pair,0)
            action = self.act(tr.pair,1)
            tr.stat_eps[7] = dict(success=int(action==7),distance_to_goal=1. if action==7 else 7.)
        tr.rollout = rollout
        rows = []
        collect_triplets(tr,lambda path,row,append:rows.append(row))
        self.assertEqual(tr.failed,{"7":1})
        self.assertEqual(tr.probes["7"][1],{0:0,2:1})
        self.assertEqual(tr.counts["matched"],2)
        self.assertEqual(len(rows),1)
        loss, _ = counterfactual_loss(tr.examples,tr.failed,tr.probes)
        loss.backward()
        self.assertLess(self.net.locator.rank[-1].bias.grad.item(),0.)
