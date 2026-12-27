"""What would repeating the same five-cycle schedule predict?"""
import argparse
import csv
from phase import HERE, POP, TWO_SD, compare, np, prior, write_csv

SHIFTS = (0., .30, .7919643409896319, 1.)
PROFILES = (("uniform",.058627), ("uniform",1/np.sqrt(3)),
            ("luna_centered",TWO_SD), ("luna_raw",TWO_SD))
BLOCK = 195
COPIES = 10


def extension():
    with np.load(POP/"observations.npz") as data:
        data = dict(data)
    with (HERE/"by_layout.csv").open() as f:
        refs = {(x["prior"], x["sd"], x["shift"], int(x["layout"])):x
                for x in csv.DictReader(f) if x["round"]=="195"}
    table = [["prior","sd","shift","round","runs","mean_majority","consensus_count",
              "layouts_with_consensus","layout0","layout1","layout2","layout3","layout4"]]
    for kind,sd in PROFILES:
        for shift in SHIFTS:
            outlook = []
            for seed in range(5):
                v,e,p = compare.design(data,seed,5)
                mu = prior(e,seed,kind,sd)
                trace = compare.simulate(v,np.tile(e,(COPIES,1)),np.tile(p,(COPIES,1)),
                                         mu,shift,shift,"shared")
                sizes = trace[BLOCK::BLOCK].max(axis=-1)
                ok = (sizes>=36).all(axis=1)
                ref = refs[kind,f"{sd:.9f}",f"{shift:.15g}",seed]
                assert ok[0].sum()==int(ref["consensus_count"])
                assert f"{(sizes[0]/40).mean():.9f}"==ref["mean_majority"]
                outlook.append((sizes,ok))
            for t in range(COPIES):
                counts = [int(ok[t].sum()) for _,ok in outlook]
                average = np.mean([sizes[t].mean()/40 for sizes,_ in outlook])
                table.append([kind,f"{sd:.9f}",f"{shift:.15g}",(t+1)*BLOCK,200,
                              f"{average:.9f}",sum(counts),np.count_nonzero(counts),*counts])
    return table


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    rows=extension()
    path=HERE/"extended.csv"
    if args.check:
        with path.open() as f:
            assert list(csv.reader(f))==[list(map(str,r)) for r in rows]
    else:
        write_csv(path,rows)
    print("Checked the first 195 rounds in every extrapolated layout.")
