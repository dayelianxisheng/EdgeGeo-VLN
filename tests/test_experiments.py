"""CPU checks for discovery, isolated outputs, model identity and paired comparisons."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from edgegeo.engine.etp_r1 import validate_checkpoint
from edgegeo.experiments.catalog import ROOT, available_phases, catalog, identifier, resolve
from edgegeo.experiments.commands import make_plan
from edgegeo.experiments.execute import check_files, execute
from edgegeo.experiments.results import compare, read_json, summarize
from edgegeo.methods import ABLATIONS


class StudyTest(unittest.TestCase):
    def plan(self, name, phase="eval", **kwargs):
        return make_plan(resolve(name, phase), Path("/models"), Path("/outputs/trial") / phase, **kwargs)

    def test_all_declared_stages_plan_without_habitat(self):
        for name, study, variant in catalog():
            for phase in available_phases(study, variant):
                with self.subTest(name=name, phase=phase):
                    plan = self.plan(name, phase)
                    self.assertEqual(plan["phase"], phase)
                    if plan["backend"] == "adapter":
                        self.assertIn(variant.get("ablation", "none"), ABLATIONS)
                        self.assertIn("--policy-sha256", plan["argv"])
                        if phase == "train":
                            self.assertEqual(plan["settings"]["iterations"], 200)
                            self.assertEqual(plan["settings"]["envs"], 8)
                            self.assertEqual(plan["settings"]["gradient_accumulation"], 1)

    def test_official_weights_are_distinct(self):
        rft = self.plan("official/etp_r1_rft")
        sft = self.plan("official/etp_r1_sft")
        self.assertTrue(rft["policy"].endswith("/ckpt.iter270.pth"))
        self.assertTrue(sft["policy"].endswith("/ckpt.iter25000.pth"))
        self.assertNotEqual(rft["policy_sha256"], sft["policy_sha256"])
        for plan in (sft, rft, self.plan("official/etpnav")):
            self.assertEqual(plan["argv"][2], "run.py")
            self.assertNotIn("--geometry-query", plan["argv"])
            self.assertEqual(plan["settings"]["episodes"], 1839)
            self.assertEqual(len(plan["policy_sha256"]), 64)

    def test_primary_baseline_uses_official_etpnav_eval(self):
        plan = self.plan("baseline")
        self.assertEqual(plan, self.plan("official/etpnav"))
        self.assertEqual(plan["variant"]["dataset"], "R2R-CE-v1.2-BERTidx")
        with self.assertRaises(ValueError):
            self.plan("baseline", "train")

    def test_study_groups_and_variant_labels_are_visible(self):
        output = subprocess.check_output(
            [sys.executable, str(ROOT / "scripts/experiment.py"), "list", "--group", "etp_r1"],
            text=True,
        )
        self.assertIn("Geometry representation and fusion", output)
        self.assertIn("geometry/G2", output)
        self.assertIn("Analytic geometry with attention residual", output)
        self.assertNotIn("official/etpnav", output)
        self.assertNotIn("future/P1", output)
        self.assertNotIn("label", self.plan("geometry/G2", "train")["variant"])
        prototype = self.plan("future/P3", "audit")
        self.assertEqual(prototype["group"], "prototypes")
        self.assertTrue(Path(prototype["argv"][2]).is_file())

    def test_invalid_combinations(self):
        for name, phase in [("geometry/stock", "train"), ("official/etpnav", "train"),
                            ("future/P3", "eval"), ("lg1/fake", "eval")]:
            with self.assertRaises(ValueError):
                self.plan(name, phase)
        with self.assertRaises(ValueError):
            self.plan("official/etpnav", checkpoint=Path("/other"))
        with self.assertRaises(ValueError):
            self.plan("geometry/G2", "train", dune=Path("/other"))
        with self.assertRaises(ValueError):
            identifier("../test")
        with self.assertRaises(ValueError):
            execute(self.plan("geometry/G1", "train"))

    def test_legacy_imports_and_checkpoint_identity(self):
        from edgegeo.runner import validate_checkpoint as old
        from edgegeo.local_map import attach_move
        from edgegeo.methods.move import attach_move as current
        self.assertIs(old, validate_checkpoint)
        self.assertIs(attach_move, current)
        cfg = dict(task="r2r", geometry={}, policy_sha256="A")
        ckpt = dict(arm="corridor", policy_sha256="B")
        with self.assertRaisesRegex(ValueError, "policy SHA256"):
            old(ckpt, cfg, "corridor")
        old(dict(arm="corridor"), dict(task="r2r", geometry={}), "corridor")

    def test_check_separates_planning_placeholders_from_real_weights(self):
        from edgegeo.experiments.preflight import check
        for variant, phase, flag in (("progress/clause", "eval", "--checkpoint"),
                                     ("local_global/both", "train", "--dune-checkpoint")):
            plan = self.plan(variant, phase)
            with patch("edgegeo.experiments.preflight.check_files",
                       return_value={plan["policy"]: "digest"}) as verify, \
                    patch("edgegeo.experiments.preflight.subprocess.run") as run:
                self.assertEqual(check(plan)["required_before_run"], [flag])
                self.assertNotIn(flag, verify.call_args.args[0]["argv"])
                self.assertNotIn(flag, run.call_args.args[0])
            with self.assertRaisesRegex(ValueError, "required"):
                execute(plan)

    def test_custom_run_owns_its_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "demo.py"
            path.write_text("print('custom test')\n")
            out = root / "run"
            plan = dict(backend="custom", upstream=tmp, output=str(out), cwd=tmp,
                        argv=[sys.executable, "-u", str(path)])
            execute(plan)
            self.assertEqual(read_json(out / "status.json")["state"], "complete")
            self.assertIn("custom test", (out / "run.log").read_text())
            with self.assertRaises(FileExistsError):
                execute(plan)

    def test_wrong_release_does_not_start_process(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run_r2r").mkdir()
            (root / "run_r2r/iter_train.yaml").touch()
            (root / "run.py").touch()
            plan = self.plan("official/etpnav")
            plan.update(upstream=tmp, output=str(root / "test"), policy_sha256="wrong")
            with self.assertRaisesRegex(ValueError, "Unpinned"):
                check_files(plan)

    def test_duplicate_ids_and_mismatched_aggregate(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "bad.json"
            f.write_text('{"7": {}, "7": {}}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_json(f)
        rows = {"1": dict(success=1, spl=0.9, oracle_success=1, distance_to_goal=2.2)}
        with self.assertRaisesRegex(ValueError, "Aggregate"):
            compare(rows, rows, {"1": ["A", "scene"]}, dict(summarize(rows), success=0))
        with self.assertRaisesRegex(ValueError, "episode sets"):
            compare(rows, {}, {}, {})

    def test_comparison_direction_and_grouping(self):
        ids = {str(k): (str(k // 3), "scene") for k in range(1839)}
        good = dict(success=1, spl=0.5, oracle_success=1, distance_to_goal=1)
        bad = dict(success=0, spl=0, oracle_success=1, distance_to_goal=5)
        ref = dict.fromkeys(ids, bad)
        ref["6"] = good
        new = dict(ref, **{"6": bad, "7": good, "8": good})
        result = compare(new, ref, ids, summarize(new))
        self.assertEqual((result["rescued"], result["regressed"], result["net"]), (2, 1, 1))
        self.assertEqual(result["routes"], 613)
