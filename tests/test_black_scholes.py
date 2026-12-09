"""AI-assisted original tests, OpenAI tools, 2026-12-08.

Method reference: Black and Scholes (1973), https://doi.org/10.1086/260062.
Checks independent identities and numerical derivatives, not research claims.
"""

import unittest

import numpy as np

from volmemory.black_scholes import call_delta, call_price, call_price_delta, put_price


class BlackScholesTests(unittest.TestCase):
    def test_known_at_the_money_example(self):
        price, delta = call_price_delta(100, 100, 1, 0.2, 0.05)
        self.assertAlmostEqual(price, 10.450583572185565, places=10)
        self.assertAlmostEqual(delta, 0.6368306511756191, places=10)

    def test_put_call_parity_vectorized(self):
        spots = np.array([70.0, 100.0, 150.0])
        strikes = np.array([100.0, 90.0, 120.0])
        tau = np.array([0.1, 0.5, 2.0])
        rate = 0.03
        calls = call_price(spots, strikes, tau, 0.25, rate)
        puts = put_price(spots, strikes, tau, 0.25, rate)
        np.testing.assert_allclose(calls - puts, spots - strikes * np.exp(-rate * tau),
                                   atol=1e-12)

    def test_delta_matches_independent_price_derivative(self):
        for spot in (70.0, 95.0, 100.0, 120.0):
            bump = 1e-3
            numeric = (call_price(spot + bump, 100, 0.4, 0.3, 0.01)
                       - call_price(spot - bump, 100, 0.4, 0.3, 0.01)) / (2 * bump)
            self.assertAlmostEqual(call_delta(spot, 100, 0.4, 0.3, 0.01),
                                   numeric, places=8)

    def test_delta_increases_with_spot_for_short_call_hedge(self):
        deltas = call_delta(np.array([90.0, 100.0, 110.0]), 100, 0.25, 0.2)
        self.assertTrue(np.all(np.diff(deltas) > 0))
        self.assertTrue(np.all((deltas > 0) & (deltas < 1)))

    def test_expiry_and_zero_volatility_limits(self):
        price, delta = call_price_delta(np.array([90, 100, 110]), 100, 0, 0.2)
        np.testing.assert_array_equal(price, [0, 0, 10])
        np.testing.assert_array_equal(delta, [0, 0.5, 1])
        price, delta = call_price_delta(100, 100, 1, 0, 0.05)
        self.assertAlmostEqual(price, 100 - 100 * np.exp(-0.05))
        self.assertEqual(delta, 1)

    def test_invalid_inputs_rejected(self):
        for arguments in ((0, 100, 1, 0.2), (100, -1, 1, 0.2),
                          (100, 100, -1, 0.2), (100, 100, 1, -0.2),
                          (100, 100, 1, np.nan)):
            with self.assertRaises(ValueError):
                call_price(*arguments)


if __name__ == "__main__":
    unittest.main()
