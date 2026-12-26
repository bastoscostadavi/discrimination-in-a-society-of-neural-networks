"""Offline design and provenance checks. --archive compares the local original receipts."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import study as s


class Design(unittest.TestCase):
    def test_plan(self):
        cases=s.panel()
        pilot=s.load_pilot(cases)
        self.assertEqual(len(s.jobs(cases,pilot,['first'])),47)
        for u in (15,35,65):
            self.assertEqual(sum(d[4]==u and d[5]==2 for d in cases.values()),40)
        for k,d in cases.items():
            self.assertNotEqual(d[0],d[1])
            self.assertIn(' -- '+str(50-15*d[3])+'\n',s.prompt(d))
            msg=[s.prompt(d,x,pilot.get((k,'first'),(70,40))) for x in ['familiar','new']]
            self.assertEqual([i for i,(a,b) in enumerate(zip(*map(str.splitlines,msg))) if a!=b],[11,16])

    def test_endpoints(self):
        # Synthetic test fixture in a temporary directory, never mixed with model data.
        cases=s.panel()
        out={}
        for k,d in cases.items():
            out[k,'first']=(50,50)
            out[k,'familiar']=(50+d[3]*(d[4]//10),50)
            out[k,'new']=(50,50)
        with tempfile.TemporaryDirectory() as temp:
            here=Path(temp)
            with patch.object(s,'save',wraps=s.save) as fn,patch.object(s,'load_pilot',return_value=s.load_pilot(cases)),patch.object(s,'HERE',here),patch('builtins.print'):
                s.finish(cases,out,False)
                self.assertEqual(fn.call_args_list[1].args[1][3]['effect'],2)
                s.finish(cases,out,True)

    def test_threshold(self):
        p=s.FITS['a_only']['params']
        root=100*s.G.cdf(-p['a_nolabels'])
        self.assertAlmostEqual(s.predict(p,root)[-1],0,places=10)
        self.assertAlmostEqual(s.predict(p,35)[-1],3.20111108,places=6)
        self.assertAlmostEqual(s.predict(p,15)[-1],-7.8238171,places=6)


def archive():
    import sys
    root=s.HERE.parents[2]/'llm-population'/'trust-intervention'
    sys.path.insert(0,str(root))
    import runner,design
    assert runner.e.CMD==s.CMD
    cases=s.panel()
    pilot=s.load_pilot(cases)
    with (s.HERE/'pilot.csv').open() as f:
        hashes={r['case']:r['receipt_sha256'] for r in csv.DictReader(f)}
    for d in design.probes():
        k=d['case']
        answer=pilot.get((k,'first'))
        if answer is not None:
            path=runner.LIVE/'first'/(k+'.json')
            assert runner.load(path,dict(**d,stage='first',prompt=s.prompt(cases[k])))==answer
            assert json.loads(path.read_text())['sha256']==hashes[k]
        for stage in ['first','familiar','new']:
            v=None if stage=='first' else (answer or (60,55))
            assert s.prompt(cases[k],stage,v)==design.probe_prompt(d,stage,v)
    print('Verified 193 receipts and the prompt generator for all 240 cases and three stages.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive',action='store_true')
    if cli.parse_args().archive: archive()
    unittest.main(argv=['verify.py'])
