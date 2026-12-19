"""Offline checks for the optional training inputs and draft market."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd

import free_data as f


class TestSources(unittest.TestCase):
    def test_only_previous_regular_season_through_cutoff(self):
        frame = pd.DataFrame({
            "season":[2021,2021,2021,2021,2022], "gsis_id":["id"]*5,
            "season_type":["Regular"]*3+["Post","Regular"],
            "game_week":["Season Total","Week 1","2","1","1"],
            "qbr_total":[90,40,55,80,100]})
        qbr = f.weekly(frame,["qbr_total"],1)
        features = f.features(qbr,[2022,2022],["id","rookie"])
        self.assertEqual(features[0].tolist(),[40,1])
        self.assertTrue(np.isnan(features[1,0]))
        self.assertEqual(features[1,1],0)

    def test_reject_weak_or_incomplete_results(self):
        results = {y:[[4,5],[3,4],[2,3]] for y in range(2022,2026)}
        self.assertTrue(f.decision(results))
        self.assertFalse(f.decision({2022:results[2022]}))
        results[2022]=[[4,5],[3,4],[2,10]]
        self.assertFalse(f.decision(results))
        results[2022]=[[4,5],[3,4],[np.nan,1]]
        self.assertFalse(f.decision(results))

    def test_adp_matching(self):
        m = SimpleNamespace(roster_name_key=lambda name,strip:name.lower())
        players = [{"name":"Test Back","id":"rb","position":"RB"}]
        meta = {"teams":12,"end_date":"2027-08-14"}
        payload = {"meta":meta,"players":[{"name":"Test Back","position":"RB","adp":21.8}]}
        self.assertEqual(f.match_adp(m,players,payload,2027,12),{"rb":21.8})
        self.assertFalse(f.match_adp(m,players*2,payload,2027,12))
        self.assertFalse(f.match_adp(m,players,payload,2026,12))
        self.assertFalse(f.match_adp(m,players,payload,2027,10))
        meta.clear()
        self.assertFalse(f.match_adp(m,players,payload,2027,12))


if __name__ == "__main__":
    unittest.main()
