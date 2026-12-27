"""Offline runner tests. Fixtures are never written to the study database."""
from contextlib import closing,redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
import collect as c


def fake(call):
    events=[dict(type="thread.started",thread_id=str(c.key(call))),dict(type="turn.completed")]
    return dict(call=call,cmd=c.command("test",Path("/unused")),returncode=0,
                request_hash=c.digest(c.WRAPPER+call["prompt"]),
                reply=f"VIEW: {call['before']}\nTRUST: 42\n",stderr="",
                stdout="\n".join(map(json.dumps,events)))


class TestReplay(unittest.TestCase):
    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            folder=Path(tmp)/"live"
            with closing(c.open_db(folder,True)) as db:
                c.collect(db,folder,5,1,fake)
                states,h,saved=c.replay(db)
                self.assertEqual(c.progress(h,saved)["verified"],200)
                c0=states[0].calls()[1]
                c.persist(db,c0,fake(c0))
                def dispatch(call):
                    self.assertNotEqual(c.key(call), c.key(c0))
                    return fake(call)
                c.collect(db,folder,5,2,dispatch)
                _,h,pending=c.replay(db)
                self.assertEqual(c.progress(h,pending)["verified"],400)
                self.assertFalse(pending)
                self.assertTrue(all(a[-1]["pro"]==a[0]["pro"] for a in h))
                with db:
                    db.execute("UPDATE reply SET hash='broken' WHERE seed=0 AND t=1 AND listener=12")
                with self.assertRaises(ValueError):
                    c.replay(db)

    def test_malformed(self):
        call=c.Society(0).calls()[0]
        for change in (dict(reply="VIEW: 35\nTRUST: 101"),dict(request_hash="changed"),dict(returncode=1),
                       dict(stdout=fake(call)["stdout"]+'\n{"item":{"type":"command_execution"}}'),
                       dict(stdout=""),dict(cmd=["wrong"]*8)):
            with self.assertRaises(ValueError):
                c.validate(call,{**fake(call),**change})

    def test_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            folder=Path(tmp)/"live"
            with closing(c.open_db(folder,True)) as db:
                def fail(call):
                    return {**fake(call),"returncode":1}
                with self.assertRaises(ValueError):
                    c.collect(db,folder,20,1,fail)
                self.assertEqual(db.execute("SELECT count(*) FROM failure").fetchone()[0],1)
                self.assertEqual(db.execute("SELECT count(*) FROM reply").fetchone()[0],0)

    def test_metrics(self):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            folder=Path(tmp)
            histories=[[dict(seed=i,round=t,consensus=0,mean_majority=.6)
                        for t in range(586)] for i in range(5)]
            c.output(folder,histories,{})
            report=json.loads((folder/"progress.json").read_text())
            self.assertEqual(report["verified"],117000)
            self.assertEqual(report["sustained_final_cycle"],[0]*5)
            self.assertEqual(len(report["cycle_endpoint_mae"]),4)


if __name__=="__main__":
    unittest.main()
