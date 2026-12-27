"""Exploratory fit on individual opinions under a centered two-point prior."""
import argparse
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import least_squares

from analyze import HERE, cal, scores, table


def observations(details, omit):
    # Express every view as support for the message actually received.
    rows = [(r["cue"], r["prior"] if sign==1 else 100-r["prior"],
             r["view_plus"] if sign==1 else 100-r["view_minus"])
            for r in details if r["cue"] in (25,35) and r["topic"]!=omit
            for sign in (1,-1)]
    return np.array(rows,dtype=float).T


def predict(data, weight, gain, shift, mu25):
    cue, prior, _ = data
    mu = np.where(cue==25, mu25, -mu25*weight/(1-weight))
    z = ndtri(prior/100)
    fw,_ = cal.compare.response(z+shift,mu/np.sqrt(2))
    return 100*ndtr(z+gain*fw)


def fit(train, weight, gain, fixed=None, nonnegative=False):
    def residual(params):
        a = params[-1] if fixed is None else fixed
        return predict(train,weight,gain,a,params[0])-train[2]
    limit = min(4, 4*(1-weight)/weight)
    if fixed is None:
        lower, upper = [0,0 if nonnegative else -4], [limit,4]
        shifts = [0,.75,2,3.5] + ([] if nonnegative else [-.75,-2,-3.5])
        starts = [[m,a] for m in (.06,.7) for a in shifts]
    else:
        lower, upper, starts = [0],[limit],[[.06],[.7]]
    results = [least_squares(residual,x,bounds=(lower,upper),max_nfev=1000) for x in starts]
    best = min((r for r in results if r.success),key=lambda r:r.cost)
    return float(best.x[-1]) if fixed is None else fixed,float(best.x[0])


def compute():
    train, e = scores(HERE/"responses.csv")
    test, _ = scores(HERE/"heldout.csv", selected=(25,35))
    # The original mixture is never re-selected using test opinions.
    w = -e[35]["mu"]/(e[25]["mu"]-e[35]["mu"])
    common = cal.FIT["a_only"]["params"]
    for gain in (common["alpha_w"],cal.FIT["no_shift"]["params"]["alpha_w"]):
        for omit in ("none",*cal.TOPICS):
            fit_data = observations(train,omit)
            validation = observations(test,omit)
            for rule,a0 in (("unchanged",0.),("zero",0.),("archived",common["a_nolabels"]),
                            ("positive_or_zero",None),("free",None)):
                a,m = (0.,0.) if rule=="unchanged" else fit(fit_data,w,gain,a0,rule=="positive_or_zero")
                def error(data):
                    d = predict(data,w,gain,a,m)-data[2]
                    return float(np.sqrt(np.mean(d*d)))
                yield dict(gain=gain,omitted_topic=omit,rule=rule,shift=a,mu25=m,mu35=-m*w/(1-w),
                           train_n=len(fit_data[0]),test_n=len(validation[0]),
                           train_rmse=error(fit_data),test_rmse=error(validation))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    rows=list(compute())
    output=HERE/"shift.csv"
    if args.check:
        assert output.read_text()==table(rows)
    else:
        output.write_text(table(rows))
    print(table([r for r in rows if r["omitted_topic"]=="none"]))
