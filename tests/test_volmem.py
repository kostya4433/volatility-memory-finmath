import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volmem import bs, stats as st
from volmem.estimators import Estimator, pdv_feature_series, pdv_features, rolling_vol, tspl_weights
from volmem.kirman import sentiment_path
from volmem.market import Params, assign_estimators, exogenous, simulate
from volmem.metrics import es_hist, stylized_facts, summarize, var_hist


class BlackScholes(unittest.TestCase):
    S, K, r, sig, tau = 100.0, 100.0, 0.05, 0.2, 1.0

    def test_reference_price_and_greeks(self):
        a = (self.S, self.K, self.tau, self.sig, self.r)
        self.assertAlmostEqual(float(bs.call_price(*a)), 10.45, places=2)
        self.assertAlmostEqual(float(bs.call_delta(*a)), 0.637, places=3)
        self.assertAlmostEqual(float(bs.gamma(*a)), 0.0188, places=4)
        self.assertAlmostEqual(float(bs.vega(*a)), 37.5, places=1)
        self.assertAlmostEqual(float(bs.call_theta(*a)), -6.41, places=2)

    def test_put_call_parity(self):
        for K in (80.0, 100.0, 125.0):
            c = bs.call_price(self.S, K, self.tau, self.sig, self.r)
            p = bs.put_price(self.S, K, self.tau, self.sig, self.r)
            self.assertAlmostEqual(float(c - p), self.S - K * math.exp(-self.r * self.tau), places=10)

    def test_pricing_equation(self):
        a = (self.S, 110.0, 0.5, self.sig, self.r)
        lhs = bs.call_theta(*a) + self.r * self.S * bs.call_delta(*a) \
            + 0.5 * self.sig ** 2 * self.S ** 2 * bs.gamma(*a)
        self.assertAlmostEqual(float(lhs), self.r * float(bs.call_price(*a)), places=10)

    def test_delta_is_derivative(self):
        eps = 1e-4
        fd = (bs.call_price(self.S + eps, 95.0, 0.3, 0.25) - bs.call_price(self.S - eps, 95.0, 0.3, 0.25)) / (2 * eps)
        self.assertAlmostEqual(float(fd), float(bs.call_delta(self.S, 95.0, 0.3, 0.25)), places=7)

    def test_crr_converges(self):
        tree = bs.crr_price(self.S, self.K, self.tau, self.sig, self.r, steps=2000)
        self.assertAlmostEqual(tree, float(bs.call_price(self.S, self.K, self.tau, self.sig, self.r)), places=2)

    def test_american_put_premium(self):
        eu = bs.crr_price(self.S, self.K, self.tau, self.sig, self.r, steps=500, kind="put")
        am = bs.crr_price(self.S, self.K, self.tau, self.sig, self.r, steps=500, kind="put", american=True)
        self.assertGreater(am, eu)
        ec = bs.crr_price(self.S, self.K, self.tau, self.sig, self.r, steps=500, kind="call")
        ac = bs.crr_price(self.S, self.K, self.tau, self.sig, self.r, steps=500, kind="call", american=True)
        self.assertAlmostEqual(ac, ec, places=10)

    def test_implied_vol_round_trip(self):
        c = float(bs.call_price(self.S, 105.0, 0.25, 0.31, 0.01))
        self.assertAlmostEqual(bs.implied_vol(c, self.S, 105.0, 0.25, 0.01), 0.31, places=8)
        self.assertTrue(math.isnan(bs.implied_vol(self.S + 1.0, self.S, 105.0, 0.25)))

    def test_atm_shortcuts(self):
        self.assertAlmostEqual(float(bs.atm_call_price(100.0, 0.25, 0.2)),
                               float(bs.call_price(100.0, 100.0, 0.25, 0.2)), places=12)
        self.assertAlmostEqual(float(bs.atm_call_delta(0.25, 0.2)),
                               float(bs.call_delta(100.0, 100.0, 0.25, 0.2)), places=12)

    def test_leland_numbers(self):
        for n, target in ((52, 0.2057), (252, 0.2123), (1008, 0.2239)):
            self.assertAlmostEqual(float(bs.leland_vol(0.2, 0.002, 1.0 / n)), target, places=3)

    def test_critical_book(self):
        for tau, target in ((1.0, 0.50), (0.5, 0.35), (0.25, 0.25), (1 / 12, 0.14)):
            self.assertAlmostEqual(float(bs.g_crit(0.2, tau)), target, places=2)


class Crowd(unittest.TestCase):
    def test_extremes(self):
        share = []
        for seed in range(8):
            n = sentiment_path(4000, np.random.default_rng(seed))[500:] / 100.0
            share.append(np.mean((n < 0.2) | (n > 0.8)))
        self.assertTrue(0.78 < np.mean(share) < 0.96, np.mean(share))

    def test_bounds(self):
        n = sentiment_path(2000, np.random.default_rng(3))
        self.assertTrue(n.min() >= 0 and n.max() <= 100)
        self.assertTrue(np.all(np.abs(np.diff(n)) <= 100))


class Estimators(unittest.TestCase):
    def test_rolling(self):
        r = np.random.default_rng(0).normal(0, 0.01, 500)
        self.assertAlmostEqual(rolling_vol(r, 20), float(np.sqrt(252) * np.std(r[-20:], ddof=1)), places=14)

    def test_kernel(self):
        w = tspl_weights(1.5, 0.05, 250)
        self.assertAlmostEqual(w.sum(), 1.0, places=12)
        self.assertTrue(np.all(np.diff(w) < 0))

    def test_features(self):
        r = np.random.default_rng(1).normal(0, 0.01, 400)
        w1, w2 = tspl_weights(1.0, 0.02, 250), tspl_weights(1.6, 0.05, 250)
        r1, sg = pdv_feature_series(r, w1, w2)
        a, b = pdv_features(r, w1, w2)
        self.assertAlmostEqual(r1[-1], a, places=12)
        self.assertAlmostEqual(sg[-1], b, places=12)
        c = np.full(300, 0.01)
        self.assertAlmostEqual(pdv_features(c, w1, w2)[1], np.sqrt(252) * 0.01, places=12)

    def test_assignment(self):
        idx = assign_estimators(63, (0.25, 0.75))
        self.assertIn(int(np.sum(idx == 0)), (15, 16))
        self.assertTrue(np.all(assign_estimators(63, (1.0,)) == 0))


class Market(unittest.TestCase):
    small = Params(steps=300, burn=100)

    def test_no_dealers_is_the_seminar_market(self):
        p = self.small.with_(g=0.0)
        res = simulate(p, 5, full=True)
        np.testing.assert_allclose(res["logp"], res["base"], atol=1e-12)

    def test_estimator_is_irrelevant_without_a_book(self):
        a = simulate(self.small.with_(g=0.0, estimators=(Estimator("rolling", 10),)), 7)
        b = simulate(self.small.with_(g=0.0, estimators=(Estimator("rolling", 120),)), 7)
        np.testing.assert_array_equal(a["logp"], b["logp"])

    def test_shares_and_cash_are_conserved(self):
        res = simulate(self.small.with_(g=0.1, estimators=(Estimator("rolling", 10),)), 11)
        self.assertLess(res["imbalance"], 1e-7)
        self.assertLess(abs(res["cash_total"]), 1e-4)

    def test_fee_ledger_matches_actual_stock_turnover(self):
        p = self.small.with_(k_leland=0.005, estimators=(Estimator("rolling", 10),))
        res = simulate(p, 11)
        expected = 0.5 * p.k_leland * res["turnover"].sum()
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(res["fees"], expected, places=8)
        self.assertAlmostEqual(res["cash_total"] + res["fees"], 0, places=7)

    def test_reported_fees_exclude_burn_in(self):
        p = self.small.with_(k_leland=0.005)
        res = simulate(p, 11)
        row = summarize(res, p)
        retained = row["turnover"] / 100 * res["Q"] * p.s0 * p.steps
        self.assertAlmostEqual(row["fees"], 0.5 * p.k_leland * retained, places=8)
        self.assertLess(row["fees"], res["fees"])

    def test_mixed_volatility_uses_the_actual_dealer_counts(self):
        rules = (Estimator("rolling", 10), Estimator("rolling", 120))
        for short, count in [(0, 0), (0.25, 15), (0.5, 31), (0.75, 47), (1, 63)]:
            with self.subTest(short=short):
                p = self.small.with_(estimators=rules, shares=(short, 1 - short))
                res = simulate(p, 11)
                row = summarize(res, p)
                estimates = res["sigma_hat"][p.burn + 1:]
                daily = (count * estimates[:, 0] + (63 - count) * estimates[:, 1]) / 63
                self.assertAlmostEqual(row["sigma_hat_mean"], 100 * daily.mean())
                self.assertAlmostEqual(row["sigma_hat_sd"], 100 * daily.std(ddof=1))
                x = res["x"][p.burn + 1:]
                calm = (x < 0.2) | (x > 0.8)
                for label, days in [("calm", calm), ("storm", ~calm)]:
                    if days.any():
                        self.assertAlmostEqual(row["sigma_hat_" + label], 100 * daily[days].mean())

    def test_net_roll_fee_belongs_to_the_replacement(self):
        # A single dealer makes the daily trade observable for each contract.
        p = Params(n_dealer=1, life=5, g=0.001, burn=5, steps=20, k_leland=0.01)
        net = simulate(p, 42)
        # Hold premiums, hedge decisions and the price path fixed while removing fees.
        sigma = float(bs.leland_vol(p.estimators[0].sigma, p.k_leland, 1 / 252))
        gross = simulate(p.with_(k_leland=0, estimators=(Estimator("fixed", sigma=sigma),)), 42)
        np.testing.assert_allclose(net["logp"], gross["logp"], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(net["contract_day"], [10, 15, 20, 25])
        fees = 0.5 * p.k_leland * net["turnover"]
        for i, expiry in enumerate(net["contract_day"]):
            issue = expiry - p.life
            self.assertGreater(fees[issue], 0)
            notional = net["q"] * np.exp(net["logp"][issue])
            paid = (gross["contract_pnl"][i] - net["contract_pnl"][i]) * notional
            self.assertAlmostEqual(paid, fees[issue:expiry].sum(), places=10)

    def test_short_gamma_amplifies_long_gamma_damps(self):
        ratio = {}
        for g in (0.1, -0.1):
            v = []
            for seed in range(6):
                exo = exogenous(self.small, seed)
                with_d = simulate(self.small.with_(g=g), seed, exo)["r"][101:].std()
                without = simulate(self.small.with_(g=0.0), seed, exo)["r"][101:].std()
                v.append(with_d / without)
            ratio[g] = np.median(v)
        self.assertGreater(ratio[0.1], 1.15)
        self.assertLess(ratio[-0.1], 0.9)

    def test_clearing_equation_holds(self):
        p = self.small.with_(g=0.12, estimators=(Estimator("rolling", 10),))
        res = simulate(p, 2, full=True)
        self.assertTrue(np.all(np.isfinite(res["logp"])))
        self.assertTrue(np.all(np.abs(res["logp"] - res["base"]) <= abs(p.g) + 1e-8))
        with self.assertRaisesRegex(ValueError, "branch_rule"):
            simulate(p.with_(branch_rule="unknown"), 2)

    def test_reproducible(self):
        p = self.small.with_(g=0.1, estimators=(Estimator("rolling", 21),))
        np.testing.assert_array_equal(simulate(p, 42)["logp"], simulate(p, 42)["logp"])

    def test_summary_runs(self):
        p = self.small.with_(g=0.1, estimators=(Estimator("rolling", 10),))
        s = summarize(simulate(p, 1), p)
        self.assertTrue(10 < s["vol"] < 200)
        self.assertGreater(s["turnover"], 0)


class Risk(unittest.TestCase):
    def test_var_and_es(self):
        loss = np.arange(1, 101, dtype=float)
        self.assertEqual(var_hist(loss, 0.99), 99.0)
        self.assertEqual(es_hist(loss, 0.975), 99.0)
        z = np.random.default_rng(0).standard_normal(400_000)
        self.assertAlmostEqual(es_hist(z, 0.975), 2.338, places=1)

    def test_gaussian_facts(self):
        f = stylized_facts(np.random.default_rng(0).normal(0, 0.01, 50_000))
        self.assertAlmostEqual(f["kurtosis"], 3.0, delta=0.15)
        self.assertAlmostEqual(f["acf_abs_5"], 0.0, delta=0.03)


class Statistics(unittest.TestCase):
    def test_holm(self):
        adj, rej = st.holm([0.01, 0.04, 0.03])
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])
        self.assertEqual(list(rej), [True, False, False])

    def test_paired_t_matches_scipy(self):
        from scipy import stats as sp
        d = np.random.default_rng(0).normal(0.2, 1.0, 60)
        mine, ref = st.paired_t(d), sp.ttest_1samp(d, 0.0)
        self.assertAlmostEqual(mine["stat"], ref.statistic, places=10)
        self.assertAlmostEqual(mine["p"], ref.pvalue, places=10)
        lo, hi = ref.confidence_interval(0.95)
        self.assertAlmostEqual(mine["ci"][0], lo, places=10)
        self.assertAlmostEqual(mine["ci"][1], hi, places=10)

    def test_hc3_recovers_slope(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(0, 1, 4000)
        y = 1.0 + 2.0 * x + rng.normal(0, 0.5 + x, 4000)
        fit = st.ols_hc3(x, y)
        self.assertTrue(fit["ci"][0] < 2.0 < fit["ci"][1])

    def test_wilcoxon_effect(self):
        d = np.random.default_rng(2).normal(0.5, 1.0, 80)
        w = st.wilcoxon_signed(d)
        self.assertTrue(w["ci"][0] < w["effect"] < w["ci"][1])
        self.assertGreater(w["rank_biserial"], 0.2)


if __name__ == "__main__":
    unittest.main()
