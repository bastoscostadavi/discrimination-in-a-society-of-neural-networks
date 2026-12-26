"""Check the fixed-time bounds, fitted phase locations, and model controls."""
from pathlib import Path
import csv
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent

def check():
    C = math.comb
    baseline = sum(C(40,i) for i in range(5)) / 2**39
    envelope = [sum(C(20,j)*C(20,n-j) for j in range(21)
                    if 0 <= n-j <= 20 and abs(2*j-n)>=16)/C(40,n)
                for n in range(41)]
    assert np.argmax(envelope)==20
    np.testing.assert_allclose([baseline,max(envelope),.5+C(40,20)/2**41],
                               [1.85702447e-7,5.29588961e-7,.562685344], rtol=1e-7)
    print("Consensus bounds:", baseline, max(envelope))
    fits = json.loads((HERE/'calibration/fits.json').read_text())['a_b']['params']
    coords = json.loads((HERE/'phase/phase_placement.json').read_text())
    labels = ["no labels", "labels only", "in-group instruction", "out-group instruction"]
    for name, prompt in zip(labels,["nolabels","labels","in","out"]):
        x = coords['fitted: '+name]
        np.testing.assert_allclose([fits['a_'+prompt],fits.get('b_'+prompt,0)],
                                   [x["a"],x["b"]], atol=1e-6)
        assert x['seeds']==20 and x['agenda_consensus']==[1.,0.]
    grid=np.load(HERE/"phase/positive.npz")
    assert grid['T_mu'].shape==(101,101)
    assert round(float(np.corrcoef(grid["T_mu"].ravel(),grid["R_muc"].T.ravel())[0,1]),3)==.936
    print("Mean majority along diagonal",.5+.5*grid['agenda_consensus'].diagonal().mean())
    for kind,design in [
        ("replicates",[(None,0,[0,0,0]),(None,1,[1,35,40])]),
        ("trust",[(-.25,0,[6,16,26]),(-.25,1,[33,40,40]),(-3,0,[40,40,40]),(-3,1,[35,39,40])])]:
        rows = list(csv.DictReader((HERE / "slice" / (kind+".csv")).open()))
        for h, use_fit, targets in design:
            for t, n in zip((5,10,500),targets):
                cell = [r for r in rows if (h is None or float(r["initial_h_mu"])==h)
                        and abs(float(r["a"])-use_fit*fits["a_nolabels"])<1e-6
                        and int(r["exchanges_per_pair"])==t]
                assert len(set(r["seed"] for r in cell))==len(cell)==40
                assert sum(int(r["consensus"]) for r in cell)==n
    print("Verified full-model control table and Haiku coordinates.")

if __name__=="__main__":
    check()
