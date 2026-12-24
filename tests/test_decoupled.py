import unittest
from types import SimpleNamespace

import torch

from edgegeo.methods.decoupled_recovery import DECOUPLED, SplitDecision, SplitRecovery, split_loss
from edgegeo.methods.recovery_options import RouteState, make_head
from edgegeo.experiments.catalog import resolve
from experiments.etpnav.failure_recovery.run import RecoveryMixin
from scripts.recovery_report import check_traces


class SplitTest(unittest.TestCase):
    def setup_state(self, name):
        self.ids = [None, "A", "B", "chosen", "other", "local", "more"]
        self.g = SimpleNamespace(node_pos={"A":(0.,0.,0.), "B":(1.,0.,0.)},
                                 shortest_dist={"B":{"A":1., "B":0.}},
                                 ghost_fronts={"chosen":["B"],"other":["A"],"local":["B"],"more":["A"]},
                                 ghost_aug_pos={"in":(1.,0.,0.)})
        self.g.front_to_ghost_dist = lambda k: (1., self.g.ghost_fronts[k][0])
        self.x = torch.randn(7, 768, requires_grad=True)
        self.net = make_head(resolve("failure_recovery/"+name, "train")["variant"])
        self.state = RouteState()
        self.net.remember(self.state, self.g, "A", [None,"A","in","other","more"],
                          torch.tensor([0.,float("-inf"),4.,2.,1.]), self.x, 0, 2)
        self.raw = torch.tensor([0.,float("-inf"),float("-inf"),3.,2.,1.,0.])

    def score(self, step=1):
        return self.net.score(self.state,self.g,"B",self.ids,self.raw,self.x,step)

    def test_independent_and_masked(self):
        for name in DECOUPLED:
            self.setup_state(name)
            self.assertIsNone(self.score(0))
            with torch.no_grad():
                self.net.risk_head.weight.fill_(.1)
                self.net.risk_head.bias.fill_(2.)
            d = self.score()
            self.assertEqual(d.indices, [4,6] if name=="hfr_split" else [4,5,6])
            self.assertIn(d.choose(.5), d.indices)
            self.raw[6] = float("-inf")
            self.assertEqual(self.score().risk.item(), d.risk.item())
            self.raw[0] = 5.
            self.assertIsNone(self.score())

    def test_detector_not_diluted_and_type_precedes_exit(self):
        d = SplitDecision(1,[2,3,4],torch.tensor([0.,.31,.29,.4]).log(),
                          ["A","A","B"],torch.tensor(.1),
                          {"options":[{"kind":k} for k in ("return","return","local")]})
        self.assertEqual(d.choose(.5),2)
        row=dict(episode="7",step=2,native="a",alternatives=["b","c","d"],executed="b",
                 diagnostics=d.diagnostics,changed=True,**d.trace())
        self.assertEqual(check_traces([row],{"7"},.5)[1]["7"]["kind"], "return")
        with self.assertRaises(ValueError):
            check_traces([dict(row,executed="d")],{"7"},.5)
        d.risk = torch.tensor(0.)
        self.assertEqual(d.choose(.5),1)

    def test_untied_gradient_and_no_leakage(self):
        for name in DECOUPLED:
            self.setup_state(name)
            d=self.score()
            d.risk.backward()
            self.assertTrue(all(p.grad is None for p in self.net.ranker.parameters()))
            self.net.zero_grad(set_to_none=True)
            d=self.score()
            (-d.logits[1:].log_softmax(0)[0]).backward()
            self.assertIsNone(self.net.risk_head.weight.grad)
            self.assertIsNone(self.x.grad)
            self.net.zero_grad(set_to_none=True)
            loss, details=split_loss([("s",self.score(),0),("f",self.score(),1)],{"s":0,"f":1})
            self.assertEqual(details["ranked_decisions"],1)
            loss.backward()
            self.assertGreater(self.net.risk_head.bias.grad.abs().sum().item(),0.)
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0
                                for p in self.net.ranker.parameters()))

    def test_no_rank_target(self):
        self.setup_state("hfr_split")
        loss, detail = split_loss([("a",self.score(),None)],{"a":1})
        loss.backward()
        self.assertEqual(detail["ranking_loss"],0)
        self.assertIsNone(self.net.ranker.rank[-1].weight.grad)

    def test_shrinking_batch_and_terminal_boundary(self):
        runner=RecoveryMixin()
        runner.training_branch=True
        runner.config=SimpleNamespace(TASK_CONFIG=SimpleNamespace(DATASET=SimpleNamespace(SPLIT="train")))
        runner.failed={}
        ids=[4,9]
        runner.envs=SimpleNamespace(current_episodes=lambda: [SimpleNamespace(episode_id=k) for k in ids])
        runner.record_terminal([False,True],[{},{"position":{"distance":[7.,3.]}}])
        ids.pop()
        runner.record_terminal([True],[{"position":{"distance":[3.01]}}])
        self.assertEqual(runner.failed,{"4":1,"9":0})
        runner.training_branch=False
        with self.assertRaises(RuntimeError):
            runner.record_terminal([True],[{}])

    def test_native_trajectory_during_training_even_with_high_risk(self):
        from collections import Counter
        from experiments.etpnav.failure_recovery.run import RecoveryMixin
        for name in DECOUPLED:
            self.setup_state(name)
            with torch.no_grad():
                self.net.risk_head.bias.fill_(10.)
            t = RecoveryMixin()
            t.branch, t.options, t.max_len = self.net, {"method":name, "threshold":.5}, 15
            t.envs = SimpleNamespace(current_episodes=lambda:[SimpleNamespace(episode_id=7)])
            class G:
                pass
            g=G()
            g.__dict__.update(vars(self.g))
            g.ghost_aug_pos["chosen"]=(2.,0.,0.)
            t.states, t.gmaps, t.counts, t.examples = {g:self.state}, [g], Counter(), []
            out = t.recover("train", 1, ["B"], {"gmap_vp_ids":[self.ids]},
                            {"global_logits":self.raw[None],"gmap_embeds":self.x[None]},
                            torch.tensor([3]), torch.tensor([4]))
            self.assertEqual(out.item(),3)
            self.assertEqual(t.examples[0][2],1)
            self.assertEqual(t.examples[0][0],"7")
            self.assertEqual(t.counts["interventions"],0)
