import unittest
from scripts.recovery_report import check_traces


class RecoveryReportTest(unittest.TestCase):
    def test_one_event_per_episode(self):
        row = dict(episode="1", step=2, alternatives=["g1", "g2"], native="g3",
                   executed="g1", changed=True, probabilities_keep_first=[.1,.75,.15])
        replay = dict(row, step=3, changed=False, executed="g3")
        eligible, events = check_traces([row, replay], {"1"}, .5)
        self.assertEqual(eligible, {"1"})
        self.assertEqual(events["1"]["step"], 2)
        with self.assertRaises(ValueError):
            check_traces([row,dict(row,step=3)], {"1"}, .5)
        with self.assertRaises(ValueError):
            check_traces([row,row], {"1"}, .5)
        with self.assertRaises(ValueError):
            check_traces([row], {"2"}, .5)

    def test_pairwise_is_not_listwise(self):
        row = dict(episode="2", step=2, alternatives=["g1", "g2"], native="g3",
                   executed="g2", changed=True, pairwise_retry_probabilities=[.7,.8],
                   diagnostics={"options":[{"kind":"return"},{"kind":"local"}]})
        _, events = check_traces([row], {"2"}, .5)
        self.assertEqual(events["2"]["kind"], "local")
        tie = dict(row, changed=False, executed="g3", pairwise_retry_probabilities=[.5,.5])
        self.assertFalse(check_traces([tie], {"2"}, .5)[1])
        with self.assertRaises(ValueError):
            check_traces([row], {"2"}, .9)
