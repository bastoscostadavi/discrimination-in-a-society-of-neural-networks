"""Offline protocol tests. Synthetic replies here never enter a results file."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import calibration as cal
import forecast
import run

EXAMPLE = (15, 25, 45, 55, 75, 85)


class Tests(unittest.TestCase):
    def test_panel(self):
        train, test = list(cal.panel()), list(cal.panel(EXAMPLE))
        self.assertEqual((len(train),len(test)),(180,80))
        self.assertEqual(len({c.key for c in train+test}),260)
        self.assertFalse({c.prior for c in train} & {c.prior for c in test})
        self.assertFalse({a for c in train for a in (c.listener,c.speaker)}
                         & {a for c in test for a in (c.listener,c.speaker)})
        for c in train+test:
            for mode in ("arguments","votes"):
                left, right = [c.render(s,mode).splitlines() for s in cal.TWOSIDES]
                self.assertEqual(len(left),len(right))
                self.assertEqual(sum(x!=y for x,y in zip(left,right)),1)
                self.assertEqual("private record" in " ".join(left),c.cue!="none")
        again = [cal.prompt([50]*5,0,1,2,-1,cue,history=[(1,1)],trust=38)
                 for cue in cal.CUES]
        self.assertEqual(len(set(again)),1)
        self.assertNotIn("private record",again[0])
        self.assertIn("38 out of 100",again[0])

    def test_identification(self):
        for fit in ("a_only","no_shift"):
            for mu in [*cal.TARGET,0]:
                v = [20,35,50,65,80]
                delta = cal.expected(v,mu,fit)
                value, error = cal.estimate(v,delta,fit)
                self.assertAlmostEqual(mu,value,places=6)
                self.assertLess(error,1e-5)
                if mu:
                    self.assertTrue(np.all(delta*mu<0))
        self.assertAlmostEqual(float(cal.TARGET.mean()),0)
        # Nonlinear influence need not average to zero under the symmetric field.
        self.assertLess(cal.expected(35,cal.TARGET).mean(),0)

    def test_no_repulsion_or_no_spread(self):
        estimates = {c:dict(mu=-.5,mean_delta=1) for c in cal.CUES}
        self.assertIsNone(cal.choose(estimates))
        for c, target in zip(EXAMPLE,cal.TARGET):
            estimates[c] = dict(mu=target/10,mean_delta=-target)
        self.assertFalse(cal.evaluate(EXAMPLE,estimates)["passed"])

    def test_assignment(self):
        rows = list(cal.assignment(EXAMPLE))
        self.assertEqual(len(rows),7800)
        self.assertEqual(len({(r["layout"],r["listener"],r["speaker"]) for r in rows}),7800)
        with np.load(cal.HERE.parent / "populations/observations.npz") as data:
            for seed in range(5):
                speakers = data["speaker"][seed]
                quantized = list(forecast.priors(speakers,seed))[2][2][:,:,0]
                for r in rows:
                    if r["layout"]==seed:
                        i,j = r["listener"]-1,r["speaker"]-1
                        self.assertNotEqual(i,j)
                        self.assertEqual(r["target_mu"],quantized[i,j])
                        self.assertEqual(cal.TARGET[list(EXAMPLE).index(r["correct"])], quantized[i,j])

    @patch("builtins.print")
    def test_mock_full_run_and_resume(self, _print):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,"HERE",Path(tmp)):
            # Keep imports real and provide an isolated receipt folder and fake transport.
            root = Path(tmp)
            with patch.object(run,"HERE",cal.HERE):
                client = run.transport(root/"live/arguments")
            client.HERE = root
            def fake_collect(job):
                key, stage, msg = job
                cue = key.split("-c")[-1]
                prior = int(key.split("-v")[-1].split("-")[0])
                # Only the six fixture cues have nonzero contrast.
                if cue.isdigit() and int(cue) in EXAMPLE:
                    mu = cal.TARGET[EXAMPLE.index(int(cue))]
                    shift = round(float(cal.expected(prior,mu)))
                else:
                    shift = 0
                view = 50 + (shift if stage=="plus" else -shift)
                r = dict(case=key,stage=stage,prompt=msg,model=client.SNAPSHOT,
                         command=client.CMD,response=f"VIEW: {view}\nTRUST: 83")
                path = client.RAW / f"{key}-{stage}.json"
                with path.open("x") as f:
                    json.dump(dict(data=r,checksum=client.digest(r)),f)
            with patch.object(run,"transport",return_value=client), patch.object(client,"collect",side_effect=fake_collect) as calls:
                run.experiment("arguments",2,False)
                self.assertFalse((root/"live/arguments/assignment.csv").exists())
                run.experiment("arguments",2,True)
                run.experiment("arguments",2,True)
                run.experiment("arguments",2,False)
                self.assertEqual(calls.call_count,520)
                with (root/"live/arguments/assignment.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))),7800)
                bad = next(client.RAW.glob("train-*.json"))
                raw = json.loads(bad.read_text())
                raw["data"]["prompt"] = "changed"
                bad.write_text(json.dumps(raw))
                with self.assertRaises(ValueError):
                    run.experiment("arguments",2,False)


if __name__=="__main__":
    unittest.main()
