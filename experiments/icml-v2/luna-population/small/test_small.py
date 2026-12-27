"""Fresh synthetic database only. These tests do not dispatch any Luna requests."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import run
from run import c,Small,PERIOD,ROUNDS,N,np
from test_collect import fake


class SmallStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run.configure()

    def test_separate_database_replay(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder=Path(tmp)/"live"
            with contextlib.closing(c.open_db(folder,True)) as db:
                c.collect(db,folder,N,1,fake)
                c.collect(db,folder,N,ROUNDS,fake)
                states,hist,saved=c.replay(db)
                self.assertEqual(c.progress(hist,saved)["verified"],840)
                self.assertEqual(len(states),1)
                self.assertEqual(len(states[0].history),56)
                self.assertTrue(all(len(memory)==15 for memory in states[0].history.values()))
                self.assertFalse(saved)
                self.assertEqual(hist[0][-1]["mean_majority"],.55)

    def test_rounds_and_cues(self):
        s=Small()
        self.assertEqual((s.cues==25).sum(),33)
        self.assertEqual((s.cues==35).sum(),23)
        for t in range(ROUNDS):
            calls=s.calls()
            self.assertEqual(len(calls),N)
            for d in calls:
                text=d["prompt"]
                self.assertIn("one of 8 agents",text)
                self.assertEqual("private record" in text,t<PERIOD)
                self.assertEqual("After your last exchange" in text,t>=PERIOD)
                self.assertEqual(text.count("  - on statement"),t//PERIOD)
                self.assertEqual(calls[d["speaker"]]["speaker"],d["listener"])
                self.assertNotEqual(d["speaker"],d["listener"])
                self.assertEqual(d["side"],1 if s.views[d["speaker"],d["topic"]]>=50 else -1)
            s.advance([(50,31)]*N)
        self.assertEqual(s.metrics()["consensus"],0)
        self.assertEqual(s.metrics()["ties"],[8]*5)
        self.assertEqual(s.calls(),[])

    def test_atomic(self):
        s=Small()
        before=s.views.copy()
        with self.assertRaises(ValueError):
            s.advance([(80,10)]*7+[(20,101)])
        np.testing.assert_array_equal(s.views,before)
        self.assertEqual(s.history,{})
        self.assertEqual(s.t,0)


if __name__=="__main__":
    unittest.main()
