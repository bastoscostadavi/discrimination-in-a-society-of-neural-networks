"""Cross-check the PDF, the main figures and selected quantitative claims."""
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import subprocess
from statistics import median, mean

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments/icml-v2"


def rows(path, **keys):
    with (EXP / path).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in keys.items())]


def row(path, **keys):
    (r,) = rows(path, **keys)
    return r


def check_build():
    draft = (HERE / "main.tex").read_text()
    original = (HERE.parent / "icml" / "main.tex").read_text()
    for tag in (r"\icmltitle{",r"\icmltitlerunning{"):
        assert next(line for line in original.splitlines() if line.startswith(tag)) in draft
    opening = original.split(r"\begin{abstract}")[1].split("The shift slightly")[0]
    assert draft.split(r"\begin{abstract}")[1].startswith(opening)
    log = (HERE / "main.log").read_text()
    for error in ("Overfull", "undefined", "multiply defined", "Rerun to get", "Missing character"):
        assert error not in log, error
    pages = subprocess.check_output(["pdftotext", "-layout", str(HERE / "main.pdf"), "-"],
                                    text=True).split("\f")
    assert "8. Conclusion" in pages[7] and "AI Disclosure Statement" in pages[7]
    assert "References" in pages[8] and "References" not in "".join(pages[:8])
    assert "??" not in "".join(pages)
    aux = (HERE / "main.aux").read_text()
    assert all(r"\newlabel{app:" + key + "}{{" + letter + "}{" in aux
               for key, letter in zip(("experiments", "estimation", "dynamics"), "ABC"))
    assert not re.search(r"\\newlabel\{app:[^}]+\}\{\{D[.}]", aux)

    excerpt = HERE / "icml-v2.pdf"
    def extract(file, *opts):
        return subprocess.check_output(["pdftotext", "-raw", *opts, str(file), "-"])
    assert extract(excerpt) == extract(HERE/"main.pdf", "-f", "1", "-l", "8")
    for n, label in enumerate(["phase", "order", "forecast-order"], 1):
        assert r"\newlabel{fig:" + label + "}{{" + str(n) + "}{" in aux
    # Figure floats must also follow the definitions in the compiled paper.
    def pdf_page(label):
        return int(re.search(r"\\newlabel\{"+re.escape(label)+r"\}\{\{[^}]*\}\{(\d+)\}", aux)[1])
    assert pdf_page("eq:alignment") <= pdf_page("eq:vote-covariance") <= pdf_page("eq:camps") < pdf_page("fig:order")
    for source in HERE.rglob("*.tex"):
        assert not re.search(r"\\(?:sub)*section\*?\{[^}\n]*\?|\\paragraph\{[^}\n]*\?", source.read_text()), source
    main_text = "".join(pages[:8])
    assert all("Figure " + str(k) + "." in main_text for k in [1, 2, 3])
    assert "Figure 4." not in main_text
    print("The main text ends on page 8. References begin on page 9.")


def check_order():
    directory = EXP / "rate/atlas"
    for name in ("phase_vectors", "vote_structure", "forecast_order"):
        file = name + ".pdf"
        assert (HERE / "figures" / file).read_bytes() == (directory / file).read_bytes()
    graphic = subprocess.check_output(["pdftotext", "-raw", str(directory/"forecast_order.pdf"), "-"],
                                      text=True)
    assert "Observed Haiku" in graphic and "Luna" not in graphic
    assert "Round" in graphic and "Cycles" not in graphic and "Refitted" not in graphic
    forecast = (HERE/"sections/forecast.tex").read_text()
    assert "a=0" not in forecast and "Switching sides" not in graphic
    switches = (HERE/"appendices/placement.tex").read_text()
    for name in ("haiku", "luna"):
        estimate = row("rate/fit.csv",model=name,rule="both")
        rate = f"{float(estimate['rate']):.2f}"
        assert (rate in graphic) == (name == "haiku")
        assert (r"\hat\lambda_{\mathrm{"+name.title()+"}}="+rate) in forecast
        # Check the reference phase separately from the held-out direction.
        grid = rows("rate/atlas/examples.csv", setting=name, t=500)
        assert len({r["seed"] for r in grid}) == len(grid) == 12
        assert all(r["a"] == estimate["a"] and r["m"] == estimate["mean_trust"]
                   and float(r["unanimous"]) == 1 for r in grid)
        initial = []
        for seed in (3, 4):
            series = rows("rate/atlas/dynamics.csv", model=name, rule="observed", seed=seed)
            assert int(series[0]["round"]) == 0
            assert int(series[-1]["round"]) == (195 if name == "haiku" else 390)
            assert float(series[-1]["M"]) > float(series[0]["M"])
            initial.append(Decimal(series[0]["majority"]))
        assert mean(initial) == Decimal(".555")
        for layout in range(5):
            case = f"layout_{layout}"
            single = row("rate/sensitivity.csv", model=name, case=case)
            runs = rows("rate/atlas/population_fits.csv", model=name, case=case, t=500)
            assert len(runs) == 12 and {r["seed"] for r in runs} == {r["seed"] for r in grid}
            assert all(r["a"] == single["a"] and r["m"] == single["mean_trust"]
                       and float(r["unanimous"]) == 1 for r in runs)
    origin = rows("rate/atlas/examples.csv", setting="origin", t=500)
    assert len(origin) == 12 and all(float(r["unanimous"]) == 0 for r in origin)
    for name in ("haiku", "luna"):
        trials = rows("rate/atlas/switching.csv", model=name, lower=40)
        assert {r["seed"] for r in trials} == {"3", "4"}
        n = sum(int(r["n"]) for r in trials)
        count = sum(int(r["switched"]) for r in trials)
        assert f"{count} of {n}" in switches
        for key in ("switched", "expected"):
            rate = 100 * sum(Decimal(r[key]) for r in trials) / n
            value = str(rate.quantize(Decimal(".1"), rounding=ROUND_HALF_UP))
            assert value+r"\%" in switches
    for time, expected in zip([10, 50, 500], [.11349, .02771, .00550]):
        cells = rows("rate/atlas/map.csv", t=time)
        assert len(cells) == 651
        gaps = [abs(float(c["T_mu"])-(40*float(c["M"])-1)/39) for c in cells]
        assert round(median(gaps), 5) == expected
    assert round(max(gaps), 3) == .234
    assert sum(float(c["T_mu"]) < .05 and float(c["B"]) > .877 for c in cells) == 73
    assert sum(float(c["T_mu"]) > .95 and float(c["M"]) > .953 for c in cells) == 460
    for llm, t, observed, predicted in [("haiku", 39, .920, .623), ("luna", 390, .751, .236)]:
        for rule, value in [("observed", observed), ("both", predicted)]:
            records = rows("rate/atlas/dynamics.csv", model=llm, round=t, rule=rule)
            held = [r for r in records if int(r["seed"]) >= 3]
            assert len(held) == 2
            avg = mean(Decimal(r["M"]) for r in held)
            assert avg.quantize(Decimal(".001"), rounding=ROUND_HALF_UP) == Decimal(str(value))
        test = row("rate/rollouts.csv", model=llm, rule="trust", layout="pooled")
        assert round(float(test["consensus_last"])*512) == (509 if llm=="haiku" else 0)
    joint = rows("rate/phase/replicate.csv", mean_trust=.2, a=.2, time=500, consensus=1)
    assert sum(int(r["two_patterns"]) for r in joint) == 54
    assert sum(float(r["majority"]) == 1 for r in joint) == 25
    print("Verified the order parameters, matched predictions and eight-page excerpt.")


def check_tables():
    source = " ".join(f.read_text() for f in HERE.rglob("*.tex"))
    compact = re.sub(r"\s+", "", source)

    def table_values(values):
        assert ("&" + "&".join(values) + r"\\") in compact, values

    for name, folder in [("channels", "channels"), ("matched", "populations")]:
        pdf = name + ".pdf"
        assert (HERE / "figures" / pdf).read_bytes() == (EXP / folder / pdf).read_bytes()

    results = "responses/results/"
    scores = results + "scores.csv"
    for model in ("persistence", "fraction", "zero", "shared", "frozen", "fixed_shift"):
        table_values([f"{float(row(scores, population='pooled', sample=k)[model]):.2f}"
                      for k in ("first", "repeat", "all")])
    for model in ("shared", "zero", "opinion_only", "trust_only", "separate"):
        values = []
        for sample in ("repeat", "repeat_opposed"):
            r = row(results + "ablations.csv", population="pooled", model=model, sample=sample)
            values.extend(f"{float(r[k]):.3f}" for k in ("adaptive", "frozen"))
            if sample == "repeat":
                assert float(r["adaptive"]) > float(r["frozen"])
        table_values(values)

    starts = json.loads((EXP / "responses/data/initial.json").read_text())
    assert sum(v[4] > 50 for v in starts["large4"]) == 18
    observed = rows(results + "endpoints.csv", model="observed")
    assert max(int(r["sustained90"]) for r in observed) == 65
    assert sum(int(r[k]) > 0 for r in observed
               for k in ("gardens", "trains", "notebooks", "museums", "meetings")) == 23
    pilot = rows("populations/observed.csv", P=1)
    assert max(int(r["first100"]) for r in pilot) == 13
    assert [sum(int(r[k]) for r in pilot) for k in ("opposed", "toward", "switched")] == [730, 730, 277]

    for p in (1, 5):
        for prior, shift in (("symmetric", "both"), ("fitted", "both"), ("fitted", "zero")):
            cond = dict(P=p, prior=prior, shift=shift, scope="shared")
            first = row("populations/comparison.csv", **cond, cycle=1)
            end = row("populations/comparison.csv", **cond, cycle=p)
            n = int(end["draws"])
            winners = "---" if n > 5 else f"{round(float(end['side_match'])*5*p)}/{5*p}"
            table_values([f"{100*float(first['majority']):.2f}", f"{100*float(end['majority']):.2f}",
                          f"{round(n*float(end['consensus']))}/{n:,}",
                          f"{100*float(end['majority_mae']):.2f}", winners])
    for scope, shift, expected in (("shared", "both", .8), ("separate", "both", 0),
                                    ("frozen", "both", 0), ("shared", "zero", 0)):
        r = row("populations/comparison.csv", P=5, prior=60, scope=scope, shift=shift, cycle=5)
        assert float(r["consensus"]) == expected

    a = "0.7919643409896319"
    for file, t in (("grid", 500), ("continuation", 5000)):
        path = f"channels/{file}.csv"
        assert [int(row(path, time=t, a_w=w, a_mu="0.3")["consensus"]) for w in ("0.0", a)] == [26, 8]
        assert all(row(path, time=t, a_w=w, a_mu=a)["unanimous"] == "40" for w in ("0.0", a))
        r = row(path, time=t, a_w=a, a_mu=a)
        assert (r["issues_reversed_vs_aw0"], r["seeds_with_reversal"]) == ("32", "20")
    for sample in ("all", "opposed"):
        cond = dict(pool="full", seed="pooled", sample=sample)
        exact = row("history/results/scores.csv", match="exact", **cond)
        binned = row("history/results/scores.csv", match="bin10", **cond)
        table_values([f"{float(r[k]):.3f}" for r, k in [(exact, "actual"), (exact, "frozen"),
                                                        (binned, "permuted"), (exact, "permuted")]])
    assert len(rows("cross-topic/pilot.csv")) == 193
    delta = [float(r["difference"]) for r in rows("cross-topic/predictions.csv", model="shared")]
    assert ",".join(f"{v:+.2f}" for v in delta) in compact
    for model in ("original","shift","trust","both"):
        def pair(name,key,prec,**extra):
            return [f"{float(row('rate/'+name+'.csv',model=llm,rule=model,**extra)[key]):.{prec}f}"
                    for llm in ("haiku","luna")]
        table_values(pair("test","rmse",3,layout="pooled",sample="all")
                     +pair("rollouts","trajectory_mae_pp",2,layout="pooled")
                     +pair("aggregate","test_mae_pp",2))
    def percent(v):
        rounded = (100*Decimal(v)).quantize(Decimal(".1"), rounding=ROUND_HALF_UP)
        return str(rounded) + r"\%"

    for llm in ("haiku", "luna"):
        est = row("rate/fit.csv", model=llm, rule="both")
        stats = [row("rate/rollouts.csv", model=llm, layout="pooled", rule=k)
                 for k in ("both", "observed")]
        table_values([f"{float(est[k]):.2f}" for k in ("a","mean_trust","rate")]
                     + [percent(r["last"]) for r in stats])
        assert all(float(r["consensus_last"]) == (llm=="haiku") for r in stats)
    issues = rows("rate/issues.csv", model="luna", layout="pooled", round=390)
    assert len(issues) == 5
    for r in issues:
        assert r["issue"].title()+"&"+percent(r["predicted"])+"&"+percent(r["observed"])+r"\\" in compact
    for name in ("placement","overview","profile"):
        assert (HERE/"figures"/(name+".pdf")).read_bytes()==(EXP/"rate"/(name+".pdf")).read_bytes()
    for m,a,expected in [(0.,0.,0),(.2,0.,3),(0.,.2,6),(.2,.2,79)]:
        group=rows("rate/phase/replicate.csv",mean_trust=m,a=a,time=500)
        assert len({r["seed"] for r in group})==100
        assert sum(int(r["consensus"]) for r in group)==expected
    print("Selected manuscript tables, contrasts, pilot counts and figure copies verified.")


if __name__ == "__main__":
    check_build()
    check_tables()
    check_order()
