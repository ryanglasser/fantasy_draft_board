"""Offline tests for time boundaries, the opportunity model and promotion."""
import unittest
import pandas as pd
import numpy as np
import opportunity as o


class TestOpportunity(unittest.TestCase):
    def test_red_zone(self):
        plays=pd.DataFrame(dict(week=[1,1,1,1,3,1],season_type=["REG"]*5+["POST"],
            yardline_100=[5,20,21,2,1,1],play_type=["pass"]*3+["no_play","pass","pass"],two_point_attempt=[0]*6,
            receiver_player_id=["r"]*6,passer_player_id=["q"]*6,rusher_player_id=[None]*6))
        out=o.red_zone(plays,1)
        self.assertEqual(out.at["r","receiver_red"],2)
        self.assertEqual(out.at["q","passer_five"],1)
        plays.loc[0,"two_point_attempt"]=1
        self.assertEqual(o.red_zone(plays,1).at["r","receiver_red"],1)

    def test_bye_and_trade_snapshots(self):
        roster=pd.DataFrame(dict(team=["A","A","A","B","B","B","C","D"],
             gsis_id=["a","a","moved","b","moved","future","old","d"],
             week=[13,13,13,14,14,15,8,14]))
        selected=o.latest_rosters(roster,14).set_index("gsis_id")
        self.assertEqual(selected.team.to_dict(),{"a":"A","b":"B","moved":"B","d":"D"})

    def test_vacancies_follow_team(self):
        stats=pd.DataFrame(dict(team=["A","A","B"],player_id=["one","two","two"],
            targets=[4,8,9],attempts=[12,0,9],carries=[7,3,4],week=[1,1,2]))
        roster=pd.DataFrame(dict(team=["A","B"],gsis_id=["one","two"]))
        volumes,left=o.team_context(stats,roster)
        self.assertEqual(volumes.at["A","targets"],12)
        self.assertEqual(left.at["A","targets"],8)
        self.assertEqual(left.at["B","targets"],0)
        context={2024:(pd.Series({"one":"A"}),volumes,left,pd.Series({"one":30}),
                       pd.DataFrame(),pd.DataFrame())}
        extra,team,_=o.inputs(context,[2025],["one"])
        self.assertEqual(team[0],"A")
        self.assertEqual(extra[0,0],30)

    def test_limits(self):
        volume=np.array([[2.,3.,1.],[3.,2.,5.],[2.,1.,4.]])
        capped=o.budget(volume,np.array(["A","A","B"]),np.array([[4,3,3],[4,3,3],[8,8,8]]))
        np.testing.assert_allclose(capped[:2].sum(0),[3,3,3])
        np.testing.assert_allclose(capped[2],volume[2])
        np.testing.assert_allclose(capped[0]/capped[1],volume[0]/volume[1])

    def test_factor_recomposition(self):
        # Seven games with offensive activity do not imply 17 healthy games.
        y=np.array([[0,3,0,0,5,7,0,0,28,40,.2,.3,0],[0]*13],float)
        f,w=o.factor_targets(y,[2025,2025],["a","b"],{2025:{"a":7}})
        self.assertAlmostEqual(f[0,0],7/17)
        self.assertEqual(w[1,1],0)
        np.testing.assert_allclose(o.compose(f),[[9.8,3,0,0],[0]*4],atol=1e-5)
        np.testing.assert_allclose(o.compose(f,np.array(["A","B"]),np.array([[5,7,5],[1,1,1]])),o.compose(f),atol=1e-5)

    def test_only_promote_consistent_wins(self):
        folds={yr:{"Baseline":[2,3],"Wins":[1,2],"Fails top":[.1,4]} for yr in o.TEST_YEARS}
        self.assertEqual(o.choose(folds),"Wins")
        folds[2023]["Wins"]=[2,1]
        folds[2025]["Wins"]=[2,1]
        self.assertEqual(o.choose(folds),"Baseline")
        del folds[2024]
        self.assertEqual(o.choose(folds),"Baseline")


if __name__=="__main__":
    unittest.main()
