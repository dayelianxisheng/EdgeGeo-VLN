"""Two synthetic episodes verify pairing, arm ordering and budget checks."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from local_global_baseline import check_stock, report, store_stock


class PairingTest(unittest.TestCase):
    def test_reuse_original_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            entries = [dict(episode_id="1", scene="A", trajectory="1")]
            result = root / "original.json"
            result.write_text('{"1":{"success":1,"spl":0.8,"path_length":4}}\n')
            settings = root / "settings.json"
            config = {"split": "val_seen", "seed": 20261118}
            settings.write_text(json.dumps(config))
            manifest = root / "dev.manifest.json"
            manifest.write_text(json.dumps({"split": "val_seen", "episodes": entries}))
            check_stock(result, settings, config, entries)
            stock = root / "eval" / "stock"
            store_stock(stock, result, settings, manifest, len(entries))
            status = json.loads((stock / "status.json").read_text())
            self.assertTrue(status["reused"])
            self.assertEqual(Path(status["result_json"]).read_bytes(), result.read_bytes())
            self.assertEqual(set(status["source"]), {"results", "settings", "manifest"})
            with self.assertRaisesRegex(ValueError, "settings differ"):
                check_stock(result, settings, dict(config, seed=9), entries)
            with self.assertRaisesRegex(ValueError, "episode IDs differ"):
                check_stock(result, settings, config, [dict(entries[0], episode_id="2")])

    def test_pairing_and_order(self):
        entries = [dict(episode_id=k, scene="A", trajectory=k) for k in ["1","2"]]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for arm in ["stock","global","local","both"]:
                run = root / "eval" / arm
                (run / "results").mkdir(parents=True)
                (run / "status.json").write_text('{"status":"complete"}')
                rows = {k: dict(success=float(k == ("1" if arm == "both" else "2")), spl=0., path_length=3.)
                        for k in ("2","1")}
                (run / "results" / "stats_ep_ckpt_0_dummy.json").write_text(json.dumps(rows))
                if arm == "stock":
                    continue
                train = root / "train" / arm
                train.mkdir(parents=True)
                status = dict(status="complete", optimizer_updates=1, gradient_accumulation=1, rollouts=8)
                (train / "status.json").write_text(json.dumps(status))
                row = dict(episode_ids=list(range(8)), local_head_grad_l1=1., global_head_grad_l1=1.)
                (train / "updates.jsonl").write_text(json.dumps(row))
            report(root / "eval", entries, root / "train", 1)
            result = json.loads((root / "eval" / "paired.json").read_text())
            change = result["pairs"]["both-vs-local"]
            self.assertIsNone(change["shared_path_delta_m"])
            self.assertEqual(result["pairs"]["local-vs-stock"]["shared_path_delta_m"], 0.)
            self.assertEqual((change["rescued"], change["lost"]), (["1"], ["2"]))
            row["episode_ids"].reverse()
            (train / "updates.jsonl").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "order"):
                report(root / "eval", entries, root / "train", 1)
