import math

import pandas as pd

from common import ROOT, read_json

OUT = ROOT / "report" / "generated"
NUM = {}


def put(key, value, nd=2, sign=False):
    if isinstance(value, str):
        NUM[key] = value
        return
    if value is None or (isinstance(value, float) and math.isnan(value)):
        NUM[key] = "n/a"
        return
    s = f"{value:+.{nd}f}" if sign else f"{value:.{nd}f}"
    NUM[key] = s.replace("-", "$-$") if not sign else s.replace("-", "$-$").replace("+", "$+$")


def sci(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    if p >= 0.001:
        return f"{p:.3f}"
    if p == 0.0:
        return "$<10^{-300}$"
    e = math.floor(math.log10(p))
    m = p / 10 ** e
    return f"${m:.1f}\\times10^{{{e}}}$"


def ci(c, nd=2, sign=False):
    f = (lambda v: f"{v:+.{nd}f}") if sign else (lambda v: f"{v:.{nd}f}")
    return f"[{f(c[0])}, {f(c[1])}]".replace("-", "$-$").replace("+", "$+$")


def num(v, nd=2, sign=False):
    if abs(v) < 0.5 * 10**(-nd):
        v = 0.0
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "$-$").replace("+", "$+$")


ARM_KEY = {"NONE": "NONE", "FIXED": "FIXED", "LONG": "LONG", "SHORT": "SHORT", "PDV": "PDV", "PDV-RV": "PDVRV"}
ARM_NAME = {"NONE": "No dealers", "FIXED": r"FIXED", "LONG": r"LONG ($w=120$)",
            "SHORT": r"SHORT ($w=10$)", "PDV": "PDV", "PDV-RV": "PDV-RV"}
SHORT_KEYS = {"vol": "vol", "kurtosis": "kurt", "es975": "es", "var99": "var", "turnover": "turn",
              "gain_mean": "gain", "gain_calm": "gaincalm", "gain_storm": "gainstorm", "gain_max": "gainmax",
              "gain_p99": "gainp", "sigma_hat_mean": "sig", "sigma_hat_sd": "sigsd", "sigma_hat_calm": "sigcalm",
              "sigma_hat_storm": "sigstorm", "vol_calm": "volcalm", "vol_storm": "volstorm", "pnl_mean": "pnl",
              "pnl_sd": "pnlsd", "iv_minus_rv": "ivrv", "multi_root_days": "multi", "acf_abs_5": "acf",
              "acf_r_1": "acfr", "max_abs_r": "maxr", "share_calm": "sharecalm"}
ND = {"gain": 3, "gaincalm": 3, "gainstorm": 3, "gainmax": 3, "gainp": 3, "acf": 3, "acfr": 3, "multi": 3,
      "sharecalm": 3}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    an = read_json("analysis.json")
    data = read_json("data_summary.json")
    cal = read_json("calibration.json")
    fit = read_json("pdv_fit.json")
    th = read_json("theory.json")

    put("data.sigma", 100 * data["sigma_star"])
    for part in ("train", "test"):
        d = data[part]
        put(f"data.{part}.n", str(d["n"]))
        put(f"data.{part}.vol", 100 * d["vol"], 1)
        put(f"data.{part}.kurt", d["kurtosis"], 1)
        for lag in (1, 5, 20):
            put(f"data.{part}.acf{lag}", d[f"acf_abs_{lag}"], 3)
        put(f"data.{part}.lev", d["leverage"], 2)
        put(f"data.{part}.acfr", d["acf_r_1"], 2)
        put(f"data.{part}.es", d["es975"], 2)
        put(f"data.{part}.var", d["var99"], 2)
        put(f"data.{part}.first", d["first"])
        put(f"data.{part}.last", d["last"])
    for lag in (1, 5, 20):
        fixed_acf = an["validation"]["FIXED"][f"acf_abs_{lag}"]
        for key in ("median", "lo", "hi"):
            put(f"fixed.acf{lag}.{key[:3]}", fixed_acf[key], 3)
    put("data.vix.train", data["vix"]["mean_train"], 1)
    put("data.vix.test", data["vix"]["mean_test"], 1)
    put("cal.scale", cal["scale"], 3)
    put("cal.kappa", cal["kappa"], 3)
    put("cal.sign", 100 * cal["sigma_noise"], 3)
    put("cal.signann", 100 * cal["sigma_noise"] * math.sqrt(252), 2)
    put("cal.g", cal["g"], 4)
    put("cal.gcrit", th["g_crit_baseline"], 4)
    put("cal.vol", cal["model_vol"], 2)
    put("cal.se", cal["model_vol_se"], 2)
    put("cal.target", cal["target_vol"], 2)
    put("cal.steps", str(len(cal["trail"])))
    put("cal.psi", 100 * th["psi"], 2)

    for which in ("vix", "rv"):
        f = fit[which]
        for k in ("beta0", "beta1", "beta2", "delta1", "delta2"):
            put(f"pdv.{which}.{k}", f[k], 4 if "delta" in k else 3)
        put(f"pdv.{which}.alpha1", f["alpha1"], 2)
        put(f"pdv.{which}.alpha2", f["alpha2"], 2)
        put(f"pdv.{which}.r2tr", f["r2_train"], 3)
        put(f"pdv.{which}.r2te", f["r2_test"], 3)
        put(f"pdv.{which}.rmsetr", 100 * f["rmse_train"], 2)
        put(f"pdv.{which}.rmsete", 100 * f["rmse_test"], 2)
        put(f"pdv.{which}.ntr", str(f["n_train"]))
        put(f"pdv.{which}.nte", str(f["n_test"]))
        for kk in ("k1", "k2"):
            for d in ("5d", "10d", "63d", "120d"):
                put(f"pdv.{which}.{kk}.{d}", 100 * f[f"{kk}_weight_{d}"], 0)
        put(f"pdv.{which}.tc1", 252 * f["delta1"] / f["alpha1"], 0)
    for w, d in fit["windows"].items():
        put(f"pdv.w{w}.vix.r2tr", d["vix"]["r2_train"], 3)
        put(f"pdv.w{w}.vix.r2te", d["vix"]["r2_test"], 3)
        put(f"pdv.w{w}.rv.r2te", d["rv"]["r2_test"], 3)
    put("pdv.two.vix.r2tr", fit["two_windows_vix"]["r2_train"], 3)
    put("pdv.two.vix.r2te", fit["two_windows_vix"]["r2_test"], 3)
    put("pdv.two.rv.r2te", fit["two_windows_rv"]["r2_test"], 3)
    _d = pd.Timestamp(fit["first_date"])
    put("pdv.first", f"{_d.day} {_d.month_name()} {_d.year}")

    for h, d in an["hypotheses"].items():
        k = h.lower()
        t, w = d["t"], d["wilcoxon"]
        nd = 3 if h == "H2" else 2
        put(f"{k}.mean", t["effect"], nd, True)
        put(f"{k}.ci", ci(t["ci"], nd, True))
        put(f"{k}.t", t["stat"], 1)
        put(f"{k}.df", str(t["df"]))
        put(f"{k}.p", sci(t["p"]))
        put(f"{k}.dz", t["dz"], 2)
        put(f"{k}.hl", w["effect"], nd, True)
        put(f"{k}.hlci", ci(w["ci"], nd, True))
        put(f"{k}.w", w["stat"], 0)
        put(f"{k}.wp", sci(w["p"]))
        put(f"{k}.rbc", w["rank_biserial"], 2)
        put(f"{k}.pholm", sci(d["p_holm"]))
        put(f"{k}.shw", d["shapiro"]["W"], 3)
        put(f"{k}.shp", d["shapiro"]["p"], 3)
        put(f"{k}.skew", d["shapiro"]["skew"], 2)
        put(f"{k}.boot", ci(d["bootstrap_ci_mean"], nd, True))
        put(f"{k}.npos", str(d["sign"]["positive"]))
        put(f"{k}.signp", sci(d["sign"]["p"]))
        put(f"{k}.rel", d["relative_pct"], 1, True)
        put(f"{k}.sd", d["sd"], nd)
    put("main.n", str(an["n_main"]))
    put("main.imbalance", f"{an['max_imbalance']:.1e}".replace("e-", r"\times10^{-").replace("{-0", "{-") + "}")
    put("main.failures", str(sum(v for k, v in an.items() if k.startswith("failures"))))

    for arm, d in an["arms"].items():
        for long_key, short in SHORT_KEYS.items():
            if long_key in d:
                put(f"arm.{ARM_KEY[arm]}.{short}", d[long_key]["mean"], ND.get(short, 2))
        put(f"arm.{ARM_KEY[arm]}.sharecalmpct", 100 * d["share_calm"]["mean"], 0)
    for pair, d in an["secondary"].items():
        for long_key, c in d.items():
            short = SHORT_KEYS[long_key]
            nd = ND.get(short, 2)
            put(f"sec.{pair}.{short}", c["mean"], nd, True)
            put(f"sec.{pair}.{short}.ci", ci(c["ci"], nd, True))
    de = an["dealer_effect"]
    put("de.ratio", de["ratio_fixed_over_none"]["mean"], 2)
    put("de.ratio.ci", ci(de["ratio_fixed_over_none"]["ci"], 2))
    put("de.diff", de["diff_fixed_minus_none"]["effect"], 2, True)
    put("de.diff.ci", ci(de["diff_fixed_minus_none"]["ci"], 2, True))
    for a in ("SHORT", "LONG", "PDV", "PDV-RV"):
        put(f"de.ratio.{ARM_KEY[a]}", de[f"ratio_{a}_over_none"]["mean"], 2)

    bk = an["book"]
    for u, c in bk["cells"].items():
        t = c["D1"]["t"]
        put(f"book.{u}.d", t["effect"], 2, True)
        put(f"book.{u}.ci", ci(t["ci"], 2, True))
        put(f"book.{u}.rel", c["relative_pct"], 1, True)
        put(f"book.{u}.ratio", c["ratio_fixed_over_none"]["mean"], 3)
        put(f"book.{u}.pred", 1 / (1 - float(u)), 3)
        put(f"book.{u}.multi", c["multi_root_days"]["SHORT"], 1)
        for a in ("NONE", "FIXED", "LONG", "SHORT"):
            put(f"book.{u}.v{a}", c["vol"][a]["mean"], 2)
    put("book.slope", bk["ols"]["slope"], 2)
    put("book.slope.ci", ci(bk["ols"]["ci"], 2))
    put("book.slope.t", bk["ols"]["stat"], 1)
    put("book.slope.r2", bk["ols"]["r2"], 2)
    put("book.rho", bk["spearman"]["effect"], 2)
    put("book.rho.ci", ci(bk["spearman"]["ci"], 2))
    put("book.n", str(bk["ols"]["n"]))
    wn = an["window"]
    for w, c in wn["cells"].items():
        for long_key, cell in c.items():
            short = SHORT_KEYS[long_key]
            put(f"win.{w}.{short}", cell["mean"], ND.get(short, 2))
    put("win.kw", wn["kruskal_vol"]["stat"], 1)
    put("win.kw.p", sci(wn["kruskal_vol"]["p"]))
    put("win.kw.eps", wn["kruskal_vol"]["epsilon2"], 2)
    put("win.kw.eps.ci", ci(wn["kruskal_vol"]["ci"], 2))
    put("win.rho", wn["spearman_vol"]["effect"], 2)
    put("win.rho.ci", ci(wn["spearman_vol"]["ci"], 2))
    put("win.rho.p", sci(wn["spearman_vol"]["p"]))
    put("win.kwu", wn["kruskal_turnover"]["stat"], 1)
    put("win.rhou", wn["spearman_turnover"]["effect"], 2)
    put("win.rhou.ci", ci(wn["spearman_turnover"]["ci"], 2))
    ll = an["leland"]
    for bp, c in ll["cells"].items():
        put(f"lel.{bp}.d", c["D1"]["effect"], 2, True)
        put(f"lel.{bp}.ci", ci(c["D1"]["ci"], 2, True))
        for a in ("SHORT", "LONG"):
            put(f"lel.{bp}.v{a}", c["vol"][a]["mean"], 2)
            put(f"lel.{bp}.d{a}", c["vs_zero"][a]["effect"], 2, True)
            put(f"lel.{bp}.sig{a}", c["sigma_hat_mean"][a], 1)
    mx = an["mixed"]
    for s, c in mx["cells"].items():
        put(f"mix.{s}.vol", c["vol"]["mean"], 2)
        put(f"mix.{s}.turn", c["turnover"], 2)
        if c["vs_all_long"]:
            put(f"mix.{s}.d", c["vs_all_long"]["effect"], 2, True)
            put(f"mix.{s}.ci", ci(c["vs_all_long"]["ci"], 2, True))

    bg = th["book_gamma"]
    put("th.gamma.closed", bg["closed_form"], 3)
    put("th.gamma.mc", bg["mc_mean"], 3)
    put("th.gamma.naive", bg["naive_all_atm"], 3)
    for u, c in th["constant_vol_market"].items():
        put(f"th.cv.{u}.ratio", c["variance_ratio_short_over_long"], 3)
        put(f"th.cv.{u}.se", c["variance_ratio_se"], 4)
        put(f"th.cv.{u}.pred", c["predicted_ratio"], 3)
        put(f"th.cv.{u}.predbook", c["predicted_ratio_book"], 3)
        put(f"th.cv.{u}.d", c["d1"], 2, True)
        put(f"th.cv.{u}.dci", ci(c["d1_ci"], 2, True))
        put(f"th.cv.{u}.rel", c["d1_relative_pct"], 1, True)
        for a in ("FIXED", "LONG", "SHORT"):
            put(f"th.cv.{u}.v{a}", c["vol"][a], 2)
    for n in (5, 10, 21, 63, 120, 250):
        put(f"th.se.{n}", 100 * th["se_of_estimate"][f"n={n}"], 1)
        put(f"th.up.{n}", 100 * th["noise_uplift"]["u=0.4"][f"n={n}"], 1)
        put(f"th.upbook.{n}", 100 * th["noise_uplift_book"]["u=0.4"][f"n={n}"], 2)
    up = th["noise_uplift"]["u=0.4"]
    put("th.h1pred", 100 * (math.sqrt((1 + up["n=10"]) / (1 + up["n=120"])) - 1), 1)
    lec = th["lecture"]
    put("lec.call", lec["call"], 2)
    put("lec.delta", lec["delta"], 3)
    put("lec.gamma", lec["gamma"], 4)
    put("lec.vega", lec["vega"], 1)
    put("lec.theta", lec["theta"], 2)
    put("lec.crr", lec["crr_500"], 3)
    put("lec.amput", lec["crr_american_put_500"], 3)
    put("lec.put", lec["bs_put"], 3)
    for k, v in lec["leland"].items():
        put(f"lec.leland.{k.replace(' ', '')}", 100 * v, 2)
    for k, v in lec["g_crit"].items():
        put(f"lec.gcrit.{k}", v, 2)

    me = read_json("mechanism.json")
    MK = {"var_total": "tot", "var_news": "news", "var_rehedge": "reh", "var_cov": "cov", "amp_rms": "amp",
          "amp_rms_calm": "ampcalm", "amp_rms_storm": "ampstorm", "mean_abs_dsigma": "dsig",
          "share_sigma_below_10": "below", "corr_B_prev_r": "corr", "gain_sd": "gainsd"}
    for arm, d in me["arms"].items():
        for long_key, short in MK.items():
            v = d[long_key]["mean"]
            if short == "below":
                put(f"mech.{ARM_KEY[arm]}.{short}", 100 * v, 1)
            else:
                put(f"mech.{ARM_KEY[arm]}.{short}", v, 1 if short in ("tot", "news", "reh", "cov") else 2)
    for key, tag in (("short_minus_long", "sl"), ("pdv_minus_short", "ps")):
        d = me[key]
        for long_key, short in MK.items():
            nd = 1 if short in ("tot", "news", "reh", "cov") else 3 if short.startswith("amp") else 2
            put(f"mech.{tag}.{short}", d[long_key]["mean"], nd, True)
            put(f"mech.{tag}.{short}.ci", ci(d[long_key]["ci"], nd, True))
        for c, short in (("var_news", "news"), ("var_rehedge", "reh"), ("var_cov", "cov")):
            put(f"mech.{tag}.share.{short}", 100 * d["shares"][c], 0, True)

    cv = me["constant_vol"]
    for c, short in (("total", "tot"), ("news", "news"), ("rehedge", "reh"), ("cov", "cov")):
        put(f"mech.cv.{short}.short", cv[c]["short"], 1)
        put(f"mech.cv.{short}.long", cv[c]["long"], 1)
        put(f"mech.cv.{short}", cv[c]["diff"], 1, True)
        put(f"mech.cv.{short}.ci", ci(cv[c]["ci"], 1, True))

    for k in list(NUM):
        v = NUM[k]
        if v.startswith("$-$") or v.startswith("$+$"):
            NUM[k + ".abs"] = v[3:]

    lines = ["% generated by scripts/08_report_numbers.py; do not edit"]
    for k in sorted(NUM):
        v = NUM[k].replace("$-$", "\\ensuremath{-}").replace("$+$", "\\ensuremath{+}")
        lines.append(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{v}}}")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")

    def table(name, rows):
        (OUT / f"{name}.tex").write_text("\n".join(rows) + "\n")

    val = an["validation"]
    head = r"Series & Volatility & Kurtosis & $r$, lag 1 & $|r|$, lag 1 & lag 5 & lag 20 & Leverage \\"
    rows = [r"\begin{tabular}{lrrrrrrr}", r"\toprule", head, r"\midrule"]
    keys = ("vol", "kurtosis", "acf_r_1", "acf_abs_1", "acf_abs_5", "acf_abs_20", "leverage")

    precision = {"kurtosis": 1, "acf_r_1": 2, "leverage": 2}

    def frow(label, d):
        cells = [f"{100 * d['vol']:.1f}\\%"] + [num(d[k], precision.get(k, 3)) for k in keys[1:]]
        return label + " & " + " & ".join(cells) + r" \\"

    rows.append(frow(r"S\&P 500, 2016--2022 (train)", val["data_train"]))
    rows.append(frow(r"S\&P 500, 2023--2026 (test)", val["data_test"]))
    rows.append(r"\midrule")

    def mrow(label, d):
        cells = [f"{100 * d['vol']['median']:.1f}\\%"] + [num(d[k]["median"], precision.get(k, 3)) for k in keys[1:]]
        return label + " & " + " & ".join(cells) + r" \\"

    def brow(d):
        cells = [f"[{100 * d['vol']['lo']:.0f}, {100 * d['vol']['hi']:.0f}]"]
        for k in keys[1:]:
            nd = precision.get(k, 3)
            cells.append(f"[{num(d[k]['lo'], nd)}, {num(d[k]['hi'], nd)}]")
        return r"\quad\footnotesize 95\% of runs & " + " & ".join(r"\footnotesize " + c for c in cells) + r" \\"

    for label, key in (("No dealers", "NONE"), ("FIXED", "FIXED"),
                       ("LONG", "LONG"), ("SHORT", "SHORT"), ("PDV", "PDV")):
        rows.append(mrow(label, val[key]))
        if key in ("NONE", "FIXED"):
            rows.append(brow(val[key]))
    rows.append(r"\midrule")
    rows.append(mrow("Gaussian returns", val["GAUSS"]))
    rows.append(mrow(r"Heston", val["HESTON"]))
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_facts", rows)

    hy = an["hypotheses"]
    rows = [r"\begin{tabular}{llrrrrrl}", r"\toprule",
            r" & Test & Effect & 95\% CI & Statistic & $p$ & Holm $p$ & Effect size \\", r"\midrule"]
    spec = (("H1", "paired $t$", "t", 2), ("H2", "Wilcoxon", "w", 3),
            ("H3", "paired $t$", "t", 2))
    for h, test, kind, nd in spec:
        d = hy[h]
        if kind == "t":
            t = d["t"]
            rows.append(f"{h} & {test} & {num(t['effect'], nd, True)} & {ci(t['ci'], nd, True)} & "
                        f"$t_{{{t['df']}}}={t['stat']:.1f}$ & {sci(t['p'])} & {sci(d['p_holm'])} & $d_z={t['dz']:.2f}$ \\\\")
        else:
            w = d["wilcoxon"]
            rows.append(f"{h} & {test} & {num(w['effect'], nd, True)} & {ci(w['ci'], nd, True)} & "
                        f"$W={w['stat']:.0f}$ & {sci(w['p'])} & {sci(d['p_holm'])} & $r_{{rb}}={w['rank_biserial']:.2f}$ \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_hypotheses", rows)

    rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r" & \multicolumn{2}{c}{Shapiro--Wilk} & Mean, bootstrap & Paired $t$ & Wilcoxon & Sign test \\",
            r" & $W$ & $p$ & 95\% CI & $p$ & $p$ & same sign of 200 \\", r"\midrule"]
    for h in ("H1", "H2", "H3"):
        d = hy[h]
        nd = 3 if h == "H2" else 2
        pos = d["sign"]["positive"]
        same = max(pos, d["sign"]["n"] - pos)
        rows.append(f"{h} & {d['shapiro']['W']:.3f} & {d['shapiro']['p']:.3f} & {ci(d['bootstrap_ci_mean'], nd, True)} & "
                    f"{sci(d['t']['p'])} & {sci(d['wilcoxon']['p'])} & {same} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_robust", rows)

    arms = an["arms"]
    cols = (("vol", "$V$, \\%", 2), ("turnover", "$U$, \\%/day", 2), ("kurtosis", "Kurtosis", 2),
            ("var99", "VaR$_{99}$, \\%", 2), ("es975", "ES$_{97.5}$, \\%", 2), ("acf_abs_5", "ACF $|r|$, 5", 2),
            ("acf_r_1", "ACF $r$, 1", 3), ("multi_root_days", "Multiple roots", ND["multi"]))
    rows = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
            "Arm & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
    for a in ("NONE", "FIXED", "LONG", "SHORT", "PDV", "PDV-RV"):
        cells = []
        for key, _, nd in cols:
            cells.append("--" if (a == "NONE" and key in ("turnover", "multi_root_days")) else num(arms[a][key]["mean"], nd))
        rows.append(ARM_NAME[a] + " & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_arms", rows)

    cols = (("vol_calm", "calm", 1), ("vol_storm", "storm", 1), ("sigma_hat_calm", "calm", 1),
            ("sigma_hat_storm", "storm", 1), ("gain_calm", "calm", 2), ("gain_storm", "storm", 2))
    rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r" & \multicolumn{2}{c}{RMS return, \%} & \multicolumn{2}{c}{Dealers' $\hat\sigma$, \%} & \multicolumn{2}{c}{Gain $G$} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            "Arm & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
    for a in ("NONE", "FIXED", "LONG", "SHORT", "PDV", "PDV-RV"):
        cells = []
        for key, _, nd in cols:
            cells.append("--" if (a == "NONE" and not key.startswith("vol")) else num(arms[a][key]["mean"], nd))
        rows.append(ARM_NAME[a] + " & " + " & ".join(cells) + r" \\")
    rows += [r"\midrule",
             r"SHORT $-$ LONG & " + " & ".join(num(an["secondary"]["SHORT-LONG"][k]["mean"], nd, True) for k, _, nd in cols) + r" \\",
             r"\quad\footnotesize 95\% CI & " + " & ".join(r"\footnotesize " + ci(an["secondary"]["SHORT-LONG"][k]["ci"], nd, True) for k, _, nd in cols) + r" \\",
             r"\bottomrule", r"\end{tabular}"]
    table("tab_regimes", rows)

    rows = [r"\begin{tabular}{rrrrrrrrrr}", r"\toprule",
            r"$u$ & \multicolumn{2}{c}{FIXED / none} & $V_{\rm long}$ & $V_{\rm short}$ & $D_1$ & 95\% CI & $t_{99}$ & $d_z$ & Relative \\",
            r" & simulated & $1/(1-u)$ & & & & & & & \\", r"\midrule"]
    for u in sorted(bk["cells"], key=float):
        c = bk["cells"][u]
        t = c["D1"]["t"]
        rows.append(f"{u} & {c['ratio_fixed_over_none']['mean']:.3f} & {1 / (1 - float(u)):.3f} & "
                    f"{c['vol']['LONG']['mean']:.2f} & {c['vol']['SHORT']['mean']:.2f} & {num(t['effect'], 2, True)} & "
                    f"{ci(t['ci'], 2, True)} & {t['stat']:.1f} & {t['dz']:.2f} & {num(c['relative_pct'], 1, True)}\\% \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_book", rows)

    cols = (("vol", "$V$, \\%", 2), ("turnover", "$U$, \\%/day", 2), ("kurtosis", "Kurtosis", 2), ("es975", "ES$_{97.5}$, \\%", 2),
            ("vol_calm", "Calm RMS", 1), ("vol_storm", "Storm RMS ($n$)", 1), ("sigma_hat_sd", "SD $\\hat\\sigma$", 1),
            ("pnl_sd", "SD P\\&L", 2))
    rows = [r"\begin{tabular}{r" + "r" * (len(cols) + 1) + "}", r"\toprule",
            "$w$ & s.e. of $\\hat\\sigma$ & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
    for w in sorted(wn["cells"], key=int):
        c = wn["cells"][w]
        cells = [num(c[k]["mean"], nd) + (f" ({c[k]['n']})" if k == "vol_storm" else "") for k, _, nd in cols]
        rows.append(f"{w} & {100 / math.sqrt(2 * int(w)):.1f}\\% & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_window", rows)

    rows = [r"\begin{tabular}{rrrrrr}", r"\toprule",
            r"$k$, b.p. & $V_{\rm long}$ & $V_{\rm short}$ & $D_1$ & 95\% CI & $\hat\sigma$, long / short \\", r"\midrule"]
    for bp in sorted(ll["cells"], key=int):
        c = ll["cells"][bp]
        rows.append(f"{bp} & {c['vol']['LONG']['mean']:.2f} & {c['vol']['SHORT']['mean']:.2f} & {num(c['D1']['effect'], 2, True)} & "
                    f"{ci(c['D1']['ci'], 2, True)} & {c['sigma_hat_mean']['LONG']:.1f} / {c['sigma_hat_mean']['SHORT']:.1f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_leland", rows)

    rows = [r"\begin{tabular}{rrrrr}", r"\toprule",
            r"Target SHORT share & $V$, \% & $V-V(\text{all LONG})$ & 95\% CI & $U$, \%/day \\", r"\midrule"]
    for s in sorted(mx["cells"], key=float):
        c = mx["cells"][s]
        d = c["vs_all_long"]
        rows.append(f"{int(100 * float(s))}\\% & {c['vol']['mean']:.2f} & " +
                    (f"{num(d['effect'], 2, True)} & {ci(d['ci'], 2, True)}" if d else "0 & --") +
                    f" & {c['turnover']:.2f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_mixed", rows)

    sec = an["secondary"]
    cols = (("iv_minus_rv", 2), ("pnl_mean", 2), ("pnl_sd", 2), ("sigma_hat_mean", 1), ("sigma_hat_sd", 1))
    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Arm & $\hat\sigma_{\rm sold}-\sigma_{\rm realised}$ & Mean P\&L & S.d. of P\&L & Mean $\hat\sigma$ & S.d. of $\hat\sigma$ \\",
            r" & points & \% of spot & \% of spot & \% & points \\", r"\midrule"]
    for a in ("FIXED", "LONG", "SHORT", "PDV", "PDV-RV"):
        rows.append(ARM_NAME[a] + " & " + " & ".join(num(arms[a][k]["mean"], nd, k in ("iv_minus_rv", "pnl_mean")) for k, nd in cols) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_pnl", rows)

    rows = [r"\begin{tabular}{lrrrr}", r"\toprule",
            r"Comparison & $\Delta V$, points & 95\% CI & $\Delta$ RMS calm & $\Delta$ RMS storm \\", r"\midrule"]
    for label, key in (("PDV $-$ SHORT (H3)", "PDV-SHORT"), ("PDV $-$ LONG", "PDV-LONG"), ("PDV $-$ FIXED", "PDV-FIXED"),
                       ("PDV-RV $-$ SHORT", "PDVRV-SHORT"), ("PDV-RV $-$ LONG", "PDVRV-LONG"),
                       ("PDV $-$ PDV-RV", "PDV-PDVRV")):
        d = sec[key]
        rows.append(f"{label} & {num(d['vol']['mean'], 2, True)} & {ci(d['vol']['ci'], 2, True)} & "
                    f"{num(d['vol_calm']['mean'], 2, True)} & {num(d['vol_storm']['mean'], 2, True)} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_pdv_pairs", rows)

    rows = [r"\begin{tabular}{lrrrr}", r"\toprule",
            r" & \multicolumn{2}{c}{Target: VIX} & \multicolumn{2}{c}{Target: volatility of the next 21 days} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"Predictor & $R^2$ train & $R^2$ test & $R^2$ train & $R^2$ test \\", r"\midrule"]
    for w in ("5", "10", "21", "63", "120", "250"):
        d = fit["windows"][w]
        rows.append(f"Rolling window, $w={w}$ & {num(d['vix']['r2_train'], 3)} & {num(d['vix']['r2_test'], 3)} & "
                    f"{num(d['rv']['r2_train'], 3)} & {num(d['rv']['r2_test'], 3)} \\\\")
    rows.append(f"Windows 10 and 120 together & {num(fit['two_windows_vix']['r2_train'], 3)} & {num(fit['two_windows_vix']['r2_test'], 3)} & "
                f"{num(fit['two_windows_rv']['r2_train'], 3)} & {num(fit['two_windows_rv']['r2_test'], 3)} \\\\")
    rows.append(r"\midrule")
    rows.append(f"Path-dependent volatility & {num(fit['vix']['r2_train'], 3)} & {num(fit['vix']['r2_test'], 3)} & "
                f"{num(fit['rv']['r2_train'], 3)} & {num(fit['rv']['r2_test'], 3)} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_pdv_fit", rows)

    rows = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
            r"Target & $\beta_0$ & $\beta_1$ & $\beta_2$ & $\alpha_1$ & $\delta_1$ & $\alpha_2$ & $\delta_2$ \\", r"\midrule"]
    for label, which in (("VIX (arm PDV)", "vix"), ("Next 21 days (arm PDV-RV)", "rv")):
        f = fit[which]
        rows.append(f"{label} & {num(f['beta0'], 3)} & {num(f['beta1'], 3)} & {num(f['beta2'], 3)} & {num(f['alpha1'], 2)} & "
                    f"{num(f['delta1'], 4)} & {num(f['alpha2'], 2)} & {num(f['delta2'], 4)} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_pdv_par", rows)

    rows = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
            r"$u$ & $V_{\rm long}$ & $V_{\rm short}$ & $D_1$, points & \multicolumn{3}{c}{Variance ratio SHORT / LONG} \\",
            r"\cmidrule(lr){5-7}",
            r" & & & & simulated (s.e.) & one option & book \\", r"\midrule"]
    for u in sorted(th["constant_vol_market"], key=float):
        c = th["constant_vol_market"][u]
        rows.append(f"{u} & {c['vol']['LONG']:.2f} & {c['vol']['SHORT']:.2f} & {num(c['d1'], 2, True)} & "
                    f"{c['variance_ratio_short_over_long']:.3f} ({c['variance_ratio_se']:.4f}) & {c['predicted_ratio']:.3f} & "
                    f"{c['predicted_ratio_book']:.3f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_constvol", rows)

    rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r" & \multicolumn{4}{c}{Annualised second moments, $\mathrm{pp}^2$} & RMS amplification & Mean $|\Delta\hat\sigma|$ \\",
            r"\cmidrule(lr){2-5}",
            r"Arm & total & $A^2$ & $B^2$ & $2E[AB]$ & of orders & points a day \\", r"\midrule"]
    for a in ("FIXED", "LONG", "SHORT", "PDV", "PDV-RV"):
        d = me["arms"][a]
        rows.append(f"{ARM_NAME[a]} & {d['var_total']['mean']:.1f} & {d['var_news']['mean']:.1f} & {d['var_rehedge']['mean']:.1f} & "
                    f"{num(d['var_cov']['mean'], 1, True)} & {d['amp_rms']['mean']:.3f} & {d['mean_abs_dsigma']['mean']:.2f} \\\\")
    rows.append(r"\midrule")
    for label, key in (("SHORT $-$ LONG", "short_minus_long"), ("PDV $-$ SHORT", "pdv_minus_short")):
        d = me[key]
        rows.append(f"{label} & {num(d['var_total']['mean'], 1, True)} & {num(d['var_news']['mean'], 1, True)} & "
                    f"{num(d['var_rehedge']['mean'], 1, True)} & {num(d['var_cov']['mean'], 1, True)} & "
                    f"{num(d['amp_rms']['mean'], 3, True)} & {num(d['mean_abs_dsigma']['mean'], 2, True)} \\\\")
        rows.append(r"\quad\footnotesize 95\% CI & " + " & ".join(
            r"\footnotesize " + ci(d[k]["ci"], nd, True) for k, nd in (("var_total", 1), ("var_news", 1), ("var_rehedge", 1),
                                                                      ("var_cov", 1), ("amp_rms", 3), ("mean_abs_dsigma", 2))) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    table("tab_mechanism", rows)

    print(len(NUM), "numbers,", len(list(OUT.glob("tab_*.tex"))), "tables written to", OUT)


if __name__ == "__main__":
    main()
