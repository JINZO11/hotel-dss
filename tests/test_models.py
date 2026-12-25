"""Validation of the model base (all inputs data-derived): LP feasibility, walk formula vs Monte Carlo, EVPI >= 0.
Run from the software folder:  python tests/test_models.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dss import data_layer as dl, model_base as mb  # noqa: E402

params = dl.segment_parameters("City Hotel", ["July", "August"])
C = dl.estimate_capacity("City Hotel")
segs = [mb.Segment(p.segment, p.adr, p.cancel_rate, p.noshow_rate, p.demand,
                   0.0) for p in params]
inp = mb.Inputs(segs, C, walk_cost=dl.walk_cost_estimate("City Hotel", ["July", "August"])["total"])

# 1. LP constraints hold
for beta in [0, 0.2, 0.5]:
    r = mb.solve_lp(inp, beta)
    x = r.booking_limits
    D = np.array([s.demand for s in segs])
    assert r.ok and x.sum() <= (1 + beta) * C + 1e-6 and np.all(x <= D + 1e-6)
    print(f"LP beta={beta:.0%}: Z={r.objective:,.0f}  sold={x.sum():.1f}  shadow={r.shadow_capacity:.2f}")

# 2. Normal-approximation walks vs Monte Carlo binomial simulation
rng = np.random.default_rng(42)
x = mb.solve_lp(inp, 0.5).booking_limits
q = np.array([s.show_rate() for s in segs])
n = np.floor(x).astype(int)
sims = sum(rng.binomial(n_s, q_s, 200_000) for n_s, q_s in zip(n, q))
mc_walks = np.maximum(sims - C, 0).mean()
an = mb.evaluate_plan(inp, n.astype(float), 1.0, 1.0)["walks"]
print(f"Expected walks: analytic {an:.3f} vs Monte Carlo {mc_walks:.3f}")
assert abs(an - mc_walks) < 0.15 * max(mc_walks, 1)

# 3. EVPI is non-negative and EVwPI >= EMV
m = dl.scenario_multipliers("City Hotel", ["July", "August"])
st = mb.build_states(m, dl.scenario_probabilities("City Hotel", ["July", "August"]))
da = mb.decision_analysis(inp, st, [0, .1, .2, .3, .4, .5, .6])
assert da["ev_wpi"] >= da["emv"] - 1e-6 and abs(st["Probability"].sum() - 1) < 1e-9
print(f"EMV={da['emv']:,.0f}  EVwPI={da['ev_wpi']:,.0f}  EVPI={da['evpi']:,.0f}  best={da['best_policy']}")
print("All model tests passed.")
