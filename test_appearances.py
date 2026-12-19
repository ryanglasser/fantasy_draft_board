"""Games missed cannot turn into zero scores for any offensive position."""
import unittest
import numpy as np
import pandas as pd
import model as m
import accuracy_research as r


class AppearanceTests(unittest.TestCase):
    def test_all_positions(self):
        for pos in m.POS:
            with self.subTest(position=pos):
                def sample(year,weeks,player="active"):
                    return [dict(season=year,week=w,position=pos,player_id=player,
                                 display_name=player,residual=2.,**{k:2. for k in r.FEATS})
                            for w in weeks]
                def inputs(weeks):
                    h=pd.DataFrame(sample(2023,weeks)+sample(2024,weeks)+sample(2023,[2],"absent"))
                    base=m.dataset(h,None,[2024],18)
                    advanced,coverage=r.panel(h,None,[2024],18)
                    self.assertEqual(len(base[0]),1)
                    self.assertEqual(coverage["2024"]["no_appearance_excluded"],1)
                    self.assertTrue(np.all(base[3]==2))
                    self.assertTrue(np.all(advanced[5]==2))
                    return (*base[:4],*advanced[:6])
                full=inputs(range(1,18))
                for weeks in ([1,2,3],[1,8,17],[4]):
                    for expected,actual in zip(full,inputs(weeks)):
                        np.testing.assert_allclose(actual,expected)
                h=pd.DataFrame(sample(2022,[1,2]))
                np.testing.assert_allclose(m.snapshot(h,2024,18,None)["active"][2],2.)

    def test_played_zero_and_missed_week(self):
        def row(pid,week,value):
            return dict(player_id=pid,position="WR",season=2025,week=week,team="A",
                        game_id=str(week),display_name=pid,**{k:value for k in m.STATS})
        stats=pd.DataFrame([row("a",1,20.),row("a",2,0.),row("b",3,10.)])
        snaps=pd.DataFrame(dict(pid=["a","a","b"],week=[1,3,3],player=["a","a","b"],
                                position=["WR"]*3,team=["A"]*3))
        games=m.played_rows(stats,snaps)
        self.assertEqual(sorted(games[games.player_id.eq("a")].week),[1,3])
        self.assertEqual(m.per_game(games,2025,m.TARGETS).at["a","fantasy_points"],10.)
