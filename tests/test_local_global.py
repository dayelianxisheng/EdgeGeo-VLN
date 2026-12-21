import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from edgegeo.dune3d import Dune3D
from edgegeo.local_global import ALL_MOVES, ARMS, LocalGlobalReadout
from edgegeo.local_map import attach_move
from edgegeo.runner import validate_checkpoint


class Graph:
    ghost_fronts = {"a": ["here"], "b": ["here"], "remote": ["other"]}
    ghost_aug_pos = {"a": 1., "b": 2.}
    node_pos = {"here": 0.}

    def front_to_ghost_dist(self, ghost):
        return 1., "here"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1), requires_grad=False)
        self.vln_bert = Obj(config=Obj(hidden_size=4))

    def forward(self, **kwargs):
        return {"global_logits": kwargs["raw"], "gmap_embeds": kwargs["nodes"]}


def corridor(start, end, *args, **kwargs):
    return torch.full((2, 3, 51), end), torch.ones(2, 3, dtype=torch.bool)


class ReadoutTest(unittest.TestCase):
    def test_zero_mask_and_branch_gradients(self):
        torch.manual_seed(3)
        x, nodes, words = [torch.randn(*shape, requires_grad=True)
                           for shape in [(4, 51), (4, 768), (3, 768)]]
        mask = torch.tensor([1, 1, 0])
        for arm, size in zip(ARMS, (51, 768, 819, 819)):
            head = LocalGlobalReadout(arm, 768)
            self.assertEqual(sum(p.numel() for p in head.parameters()), size)
            l, g = head(x, nodes, words, mask)
            self.assertFalse(l.detach().ne(0).any() or g.detach().ne(0).any())
            (l + g).sum().backward()
            self.assertTrue(all(v > 0 for v in head.gradients().values()))
            self.assertTrue(all(t.grad is None for t in (x, nodes, words)))
            with torch.no_grad():
                for p in head.parameters():
                    p.fill_(.01)
                l, g = head(x, nodes, words, mask)
                padded = words.clone()
                padded[-1] = float("nan")
                self.assertTrue(torch.equal(g, head(x, nodes, padded, mask)[1]))
                self.assertFalse(head(x, nodes, words, mask * 0)[1].detach().ne(0).any())
                self.assertTrue(torch.equal(l, head(x, nodes, -words, mask)[0]))
                self.assertTrue(torch.allclose(-g, head(x, nodes, -words, mask)[1]))
                self.assertEqual(bool(g.detach().ne(0).any()), arm != ARMS[0])
                self.assertEqual(bool(l.detach().ne(0).any()), arm != ARMS[1])

    @patch("edgegeo.local_map.describe_single_corridor", side_effect=corridor)
    @patch("edgegeo.local_map.install_rollout")
    @patch("edgegeo.local_map.EdgeRuntime")
    def test_direct_only_stop_and_empty_rows(self, runtime_cls, _, __):
        runtime = runtime_cls.return_value
        runtime.counts = dict(candidate_edges=0, observed_edges=0, calls=0)
        runtime.context = [("here", None, (), (0,0,0), 0)] * 3
        net = Net()
        trainer = Obj(policy=Obj(net=net), gmaps=[Graph() for _ in range(3)], _nav_gmap_variable=None)
        _, head = attach_move(trainer, dict(ablation=ARMS[2], depth_stride=4),
                              Dune3D([.1, .1, .7]).state_dict())
        inf = float("inf")
        raw = torch.tensor([[0.,2.,1.,-.5,-inf], [4.,2.,1.,-.5,-inf], [1.,-inf,-inf,-inf,-inf]])
        batch = dict(mode="navigation", raw=raw, nodes=torch.randn(3,5,4),
                     gmap_vp_ids=[[None, "a", "b", "remote", "here"]]*3,
                     gmap_masks=torch.ones_like(raw).bool(),
                     gmap_visited_masks=torch.tensor([[0,0,0,0,1]]*3).bool(),
                     txt_embeds=torch.randn(3,2,4), txt_masks=torch.ones(3,2).bool())
        self.assertEqual(net(**batch)["edgegeo_move_choice"].tolist(), [1,0,0])
        with torch.no_grad():
            head.local_head.weight[0,0] = 2.
        output = net(**batch)
        self.assertEqual(output["edgegeo_move_choice"].tolist(), [2,0,0])
        adjusted = output["edgegeo_train_logits"]
        self.assertTrue(torch.allclose(raw.softmax(1)[:,0], adjusted.softmax(1)[:,0]))
        F.cross_entropy(adjusted, torch.tensor([1,0,0])).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in head.parameters()))
        net.eval()
        indices, local, task = net(**batch)["edgegeo_components"][0]
        self.assertEqual(indices.tolist(), [0,1])
        self.assertEqual(local.tolist(), [2.,4.])
        self.assertFalse(task.detach().ne(0).any())

    @patch("edgegeo.local_map.describe_single_corridor", side_effect=corridor)
    @patch("edgegeo.local_map.install_rollout")
    @patch("edgegeo.local_map.EdgeRuntime")
    def test_all_moves_only_global_can_score_indirect(self, runtime_cls, *_):
        runtime = runtime_cls.return_value
        runtime.counts = dict(candidate_edges=0, observed_edges=0, calls=0)
        runtime.context = [("here", None, (), (0, 0, 0), 0)] * 4
        net = Net()
        trainer = Obj(policy=Obj(net=net), gmaps=[Graph() for _ in range(4)], _nav_gmap_variable=None)
        _, head = attach_move(trainer, dict(ablation=ALL_MOVES, depth_stride=4),
                              Dune3D([.1, .1, .7]).state_dict())
        inf = float("inf")
        # Indirect, direct, visited, padding. Last two rows lack any direct MOVE.
        raw = torch.tensor([[0., 1., 2., -inf, -inf], [3., 1., 2., -inf, -inf],
                            [0., 1., -inf, -inf, -inf], [1., -inf, -inf, -inf, -inf]])
        nodes = torch.zeros(4, 5, 4)
        nodes[:, 1, 0] = 1.
        nodes[:, 3:] = float("nan")
        batch = dict(mode="navigation", raw=raw, nodes=nodes,
                     gmap_vp_ids=[[None, "remote", "b", "here", None]]*4,
                     gmap_masks=torch.tensor([[1, 1, 1, 1, 0]]*4).bool(),
                     gmap_visited_masks=torch.tensor([[0, 0, 0, 1, 0]]*4).bool(),
                     txt_embeds=nodes[:, 1:2], txt_masks=torch.ones(4, 1).bool())
        self.assertEqual(net(**batch)["edgegeo_move_choice"].tolist(), [2, 0, 1, 0])
        with torch.no_grad():
            head.local_head.weight[0, 0] = .25
            head.global_head.weight[0, 0] = 1.
        out = net(**batch)
        self.assertEqual(out["edgegeo_move_choice"].tolist(), [1, 0, 1, 0])
        scores = out["edgegeo_train_logits"]
        self.assertTrue(torch.allclose(scores.softmax(1)[:, 0], raw.softmax(1)[:, 0]))
        F.cross_entropy(scores, torch.tensor([1, 2, 1, 0])).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                            for p in head.parameters()))
        net.eval()
        out = net(**batch)
        self.assertEqual(out["edgegeo_direct_indices"], [[1], [1], [], []])
        idx, local, task = out["edgegeo_components"][0]
        self.assertEqual(idx.tolist(), [0, 1])
        self.assertEqual(local.tolist(), [0., .5])
        self.assertGreater(task[0].item(), 2.)
        self.assertEqual(out["edgegeo_components"][2][0].tolist(), [0])
        self.assertEqual(out["edgegeo_components"][3][0].numel(), 0)
        with self.assertRaisesRegex(ValueError, "ablation"):
            validate_checkpoint(dict(arm="corridor", geometry_ablation="move-lg-both"),
                                dict(task="r2r", geometry=dict(ablation=ALL_MOVES)), "corridor")

    def test_checkpoint_arm(self):
        data = dict(arm="corridor", geometry_ablation=ARMS[0])
        with self.assertRaisesRegex(ValueError, "ablation"):
            validate_checkpoint(data, dict(task="r2r",geometry=dict(ablation=ARMS[2])), "corridor")


if __name__ == "__main__":
    unittest.main()
