import unittest
import torch
from edgegeo.experiments.catalog import resolve
from edgegeo.methods.moon_repair import MoonRepair
from edgegeo.methods.recovery_options import RouteState
from scripts.recovery_report import check_traces


class Graph:
    node_pos = {"A": [0.,0.,0.], "B": [1.,0.,0.]}
    ghost_aug_pos = {"g0": [1.,0.,0.], "g1": [0.,0.,1.], "g2": [1.,0.,1.], "g3": [2.,0.,0.]}
    ghost_fronts = {"g0":["A"], "g1":["A"], "g2":["B"], "g3":["B"]}
    shortest_dist = {"A":{"A":0.}, "B":{"A":1., "B":0.}}
    def front_to_ghost_dist(self, g):
        return 1.,self.ghost_fronts[g][0]


class TestMoonRepair(unittest.TestCase):
    def test_eval_only(self):
        with self.assertRaises(ValueError):
            resolve("failure_recovery/moon_repair","train")
        self.assertEqual(resolve("failure_recovery/moon_repair","eval")["variant"]["alpha"],.01)

    def test_gate_state_and_ranking(self):
        model = MoonRepair()
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        model.judge.readout.weight.zero_()
        model.judge.readout.bias.fill_(1.)
        s, g = RouteState(), Graph()
        x = torch.randn(6,768)
        first = (s,g,"A",[None,"A","g0","g1"],torch.tensor([0.,float("-inf"),2.,1.]),x,0)
        self.assertIsNone(model.score(*first))
        model.remember(*first,2)
        model.judge.readout.bias.fill_(3.)
        second = (s,g,"B",[None,"A","B","g1","g2","g3"],
                  torch.tensor([0.,float("-inf"),float("-inf"),1.,2.,3.]),x,1)
        d = model.score(*second)
        self.assertEqual(d.diagnostics["window"],[1.,3.])
        self.assertEqual(d.choose(2.),5)
        self.assertIn(d.choose(1.99),[3,4])
        self.assertEqual(set(d.route()[2]),{"local","return"})
        ids=second[3]
        trace=dict(episode="1",step=2,native="g3",executed=ids[d.choose(1.99)],changed=True,
                   alternatives=[ids[i] for i in d.indices],diagnostics=d.diagnostics,**d.trace())
        self.assertEqual(len(check_traces([trace],{"1"},1.99)[1]),1)
        stop = list(second)
        stop[4]=torch.tensor([8.,float("-inf"),float("-inf"),1.,2.,3.])
        self.assertIsNone(model.score(*stop))
        self.assertEqual(s.moon_window,[1.,3.])
