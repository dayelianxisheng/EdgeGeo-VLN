import unittest

import torch

from edgegeo.future import CandidateKey, FutureBranch, Spec, predict_current, prediction_loss
from edgegeo.future import targets as t
from edgegeo.future.model import ego_offsets
from scripts.audit_future import example_label, fixture, frame


A = CandidateKey("demo", "r0", 0, "a")
B = CandidateKey("demo", "r0", 0, "b")


class FutureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.data = fixture(16)

    def test_all_five_arms_zero_init_and_isolated_gradients(self):
        for arm in ("P1", "P2", "P3", "P4", "P5"):
            with self.subTest(arm=arm):
                spec = Spec(arm, landmarks=("door", "stairs"), rooms=("hall", "kitchen"))
                model = FutureBranch(spec, 16)
                decision = predict_current(model, **self.data)
                pred = decision.prediction
                self.assertEqual(pred.keys, (A, B))
                self.assertEqual(decision.slots.tolist(), [1, 3])
                self.assertEqual(decision.choice.item(), 1)
                self.assertTrue(torch.equal(decision.train_logits, self.data["out"]["global_logits"][0]))
                self.assertTrue((pred.delta == 0).all())
                for name, n in spec.sizes.items():
                    self.assertEqual(pred.values[name].shape, (2, n))
                    pred.raw[name].retain_grad()
                label = example_label(spec, A, self.data["dune"])
                report = prediction_loss(pred, [label])
                self.assertTrue(torch.isfinite(report.total))
                report.total.backward()
                self.assertGreater(model.context.weight.grad.abs().sum().item(), 0)
                self.assertIsNone(model.score.weight.grad)
                for value in pred.raw.values():
                    self.assertTrue((value.grad[1] == 0).all())
                self.assertIsNone(self.data["out"]["gmap_embeds"].grad)
                self.assertIsNone(self.data["kwargs"]["txt_embeds"].grad)
                self.assertTrue(all(p.grad is None for p in self.data["dune"].parameters()))

    def test_move_readout_can_change_choice_without_changing_stop_mass(self):
        model = FutureBranch(Spec("P3"), 16)
        first = predict_current(model, **self.data)
        path = first.prediction.values["path"]
        with torch.no_grad():
            model.score.weight.copy_(100 * (path[1]-path[0]))
        d = predict_current(model, **self.data)
        self.assertEqual(d.choice.item(), 3)
        raw = self.data["out"]["global_logits"][0]
        self.assertTrue(torch.allclose(d.train_logits.softmax(0)[[0, 2]], raw.softmax(0)[[0, 2]], atol=1e-6))
        self.assertEqual(d.train_logits[0], raw[0])
        self.assertTrue(torch.isneginf(d.train_logits[4]))
        (-d.train_logits.log_softmax(0)[1]).backward()
        self.assertGreater(model.score.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(model.head.weight.grad)
        self.assertIsNone(self.data["kwargs"]["gmap_img_fts"].grad)
        self.assertIsNone(self.data["out"]["gmap_embeds"].grad)

    def test_stop_indirect_empty_and_masked(self):
        model = FutureBranch(Spec("P5"), 16)
        with torch.no_grad():
            model.score.weight.fill_(100)
        raw = self.data["out"]["global_logits"][0]
        for native in (0, 2):
            raw[native] = 5
            d = predict_current(model, **self.data)
            self.assertEqual(d.choice.item(), native)
            self.assertTrue(torch.equal(d.train_logits, raw))
            raw[native] = 0
        self.data["kwargs"]["gmap_visited_masks"][0, 1] = True
        self.data["kwargs"]["gmap_masks"][0, 3] = False
        raw[[1, 3]] = -float("inf")
        d = predict_current(model, **self.data)
        self.assertEqual(d.prediction.keys, ())
        self.assertTrue(torch.equal(d.train_logits, raw))
        report = prediction_loss(d.prediction, [])
        self.assertEqual(report.total.item(), 0)
        report.total.backward()

    def test_join_by_identity_and_reject_mismatches(self):
        spec = Spec("P5")
        model = FutureBranch(spec, 16)
        pred = predict_current(model, **self.data).prediction
        a = t.outcome_target(spec, A, executed=True, complete=True, success=False, recovery_m=2.)
        b = t.outcome_target(spec, B, executed=True, complete=True, success=True, remaining_m=5.)
        x, y = prediction_loss(pred, [a, b]), prediction_loss(pred, [b, a])
        self.assertTrue(torch.allclose(x.total, y.total))
        self.assertEqual(x.counts, {"success": 2, "remaining_m": 1, "recovery_m": 1})
        for bad in ([a, a], [a._replace(key=A._replace(rollout="other"))],
                    [a._replace(key=A._replace(step=1))], [a._replace(spec=Spec("P3"))]):
            with self.assertRaises(ValueError):
                prediction_loss(pred, bad)
        with self.assertRaises(ValueError):
            model([A, A], torch.randn(2, 16), torch.randn(2, 3))

    def test_p1_empty_free_corridor_has_no_point_teacher(self):
        spec = Spec("P1")
        label = t.dune_target(spec, A, frame([0, 0, 0], .9), [0, 0, 0], [0, 0, -2], self.data["dune"])
        self.assertFalse(label.fields["dune"].known.any())

    def test_p2_observed_blockage_unknown_and_certified_free(self):
        spec = Spec("P2", rows=3, cols=3)
        for middle, known, value in [([-1, -1, -1], False, 0), ([1, 1, 1], True, 0),
                                     ([1, 0, 1], True, 1), ([0, 1, -1], True, 1)]:
            grid = [[0, 0, 0], middle, [0, 0, 0]]
            target = t.occupancy_target(spec, A, grid).fields
            self.assertEqual(target["connected"].known.item(), known)
            self.assertEqual(target["connected"].value.item(), value)
            self.assertEqual(target["occupied"].known.sum().item(), 9-middle.count(-1))
        empty = t.depth_grid(spec, [0, 0, 1], [0, 0, 0], [frame([0, 0, 0], 0.)])
        self.assertTrue((empty == -1).all())
        self.assertFalse(t.occupancy_target(spec, A, empty).fields["connected"].known.item())

    def test_p2_only_verified_landing_can_fill_the_camera_blind_spot(self):
        spec = Spec("P2", rows=3, cols=3)
        args = (spec, [0, 0, 1], [0, 0, 0], [])
        self.assertEqual(t.depth_grid(*args, landing=[.3, 0, 0])[0, 1], -1)
        grid = t.depth_grid(*args, landing=[.05, 0, 0])
        self.assertEqual(grid[0, 1], 0)
        self.assertEqual((grid == -1).sum().item(), 8)
        self.assertFalse(t.occupancy_target(spec, A, grid).fields["connected"].known.item())

    def test_p3_turn_interpolation_height_and_truncation(self):
        spec = Spec("P3", steps=4)
        start, end = [0, 0, 1], [0, 0, 0]
        path = t.path_target(spec, A, start, end, [end, end, [0, 0, -1], [1.2, 1.6, -1]],
                             matched=True).fields["path"]
        self.assertTrue(torch.allclose(path.value[:9], torch.tensor([0., 1., 0., .6, 1., .8, 1.2, 1., 1.6])))
        self.assertEqual(path.known.tolist(), [True]*9+[False]*3)
        rotated = t.path_target(spec, A, [-1, 0, 0], end, [end, [1, 0, 0], [1, 1.6, 1.2]],
                                matched=True).fields["path"]
        self.assertTrue(torch.allclose(path.value, rotated.value))
        self.assertFalse(t.path_target(spec, B, start, end, [], matched=False).fields)
        with self.assertRaises(ValueError):
            t.path_target(spec, A, start, end, [start, end], matched=True)
        offsets = ego_offsets(start, [[1, .3, -1]], self.data["frame"])
        self.assertTrue(torch.allclose(offsets, torch.tensor([[1., 2., .3]])))

    def test_p4_partial_visibility_and_nonfinite_masks(self):
        spec = Spec("P4", landmarks=("door", "chair", "stairs"), rooms=("hall", "kitchen"))
        pred = predict_current(FutureBranch(spec, 16), **self.data).prediction
        label = t.semantic_target(spec, A, {"door": True, "chair": False})
        label.fields["landmark"].value[2] = float("nan")
        report = prediction_loss(pred, [label])
        self.assertTrue(torch.isfinite(report.total))
        self.assertEqual(report.counts, {"landmark": 2, "room": 0})
        label.fields["landmark"].value[0] = float("nan")
        with self.assertRaises(ValueError):
            prediction_loss(pred, [label])
        with self.assertRaises(ValueError):
            t.semantic_target(spec, A, {"unknown": True})

    def test_p5_incomplete_is_not_failure(self):
        spec = Spec("P5")
        pred = predict_current(FutureBranch(spec, 16), **self.data).prediction
        for executed in (False, True):
            target = t.outcome_target(spec, A, executed=executed, complete=False)
            self.assertEqual(prediction_loss(pred, [target]).total.item(), 0)
            with self.assertRaises(ValueError):
                t.outcome_target(spec, A, executed=executed, complete=False, success=False)
        with self.assertRaises(ValueError):
            t.outcome_target(spec, A, executed=True, complete=True, success=False, remaining_m=1.)
        self.assertTrue((pred.values["recovery_m"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
