"""
MODEL BASE MANAGEMENT SUBSYSTEM (Sprague & Carlson - MBMS layer)

The DSS answers two linked questions for one hotel night:
  (a) HOW MANY rooms should be sold beyond physical capacity (overbooking level), and
  (b) HOW the authorised rooms should be ALLOCATED across price segments.

Model 1 - Linear Programming allocation model (solved with HiGHS via scipy)
       max   Z = sum_s  p_s * q_s * x_s
       s.t.  sum_s x_s <= (1 + beta) * C            authorised capacity (capacity + overbooking)
             L_s <= x_s <= D_s                      contract floors / segment demand ceilings
   x_s  : booking limit (rooms sold) for segment s
   p_s  : average daily rate (ADR) of segment s
   q_s  : show-up rate of segment s = 1 - cancellation rate - no-show rate
   C    : physical room capacity, beta : overbooking ratio, D_s : demand, L_s : contract floor
   The dual value of the capacity constraint is the shadow price of one extra authorised room.

Model 2 - Expected net revenue of a booking plan under uncertain show-ups
   Arrivals A = sum_s Bernoulli(q_s) over sold rooms, approximated by
   A ~ Normal(mu, sigma^2) with mu = sum_s q_s y_s and sigma^2 = sum_s q_s (1 - q_s) y_s,
   y_s = min(x_s, D_s).  With phi / Phi the standard normal pdf / cdf and z = (mu - C) / sigma:
       E[walks] = E[(A - C)+] = (mu - C) * Phi(z) + sigma * phi(z)
       E[net revenue] = sum_s p_s q_s y_s - w * E[walks]
   w : cost of walking (relocating) one guest = refund + alternative hotel + goodwill.

Model 3 - Decision analysis under risk (scenarios, EV, EVPI)
   Alternatives a : overbooking policies beta_a (allocation from Model 1 under base forecast)
   States k       : Demand {Low, Base, High} x Cancellation {Low, Base, High}, probability pi_k
   Payoff R(a,k)  : Model 2 evaluated in state k
   EV(a) = sum_k pi_k R(a,k);  EMV = max_a EV(a)
   EVwPI = sum_k pi_k max_beta R*(beta, k)  (plan re-optimised knowing the state)
   EVPI  = EVwPI - EMV  = most the hotel should pay for a perfect demand/cancellation forecast.

Model 4 - What-If / sensitivity analysis (overbooking curve, one-way curves, tornado).

This module contains no data access code and no user-interface code.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm


@dataclass
class Segment:
    name: str
    price: float        # p_s
    cancel: float       # cancellation rate
    noshow: float       # no-show rate
    demand: float       # D_s (gross room requests per night)
    floor_share: float = 0.0   # contractual minimum as a share of demand

    def show_rate(self, cancel_mult: float = 1.0, noshow_mult: float = 1.0) -> float:
        c = min(1.0, self.cancel * cancel_mult)
        n = min(1.0, self.noshow * noshow_mult)
        return max(0.0, 1.0 - c - n)


@dataclass
class Inputs:
    segments: list[Segment]
    capacity: float
    walk_cost: float
    demand_mult: float = 1.0      # global What-If multipliers
    cancel_mult: float = 1.0
    noshow_mult: float = 1.0
    price_mult: float = 1.0


@dataclass
class LPResult:
    status: str
    ok: bool
    allocation: pd.DataFrame = field(default_factory=pd.DataFrame)
    objective: float = 0.0
    booking_limits: np.ndarray = field(default_factory=lambda: np.zeros(0))
    total_sold: float = 0.0
    overbooked_rooms: float = 0.0
    expected_arrivals: float = 0.0
    shadow_capacity: float = 0.0


def _vectors(inp: Inputs, dm: float, cm: float):
    p = np.array([s.price * inp.price_mult for s in inp.segments])
    q = np.array([s.show_rate(cm, inp.noshow_mult) for s in inp.segments])
    D = np.array([s.demand * dm for s in inp.segments])
    L = np.minimum(np.array([s.floor_share for s in inp.segments]) * D, D)
    return p, q, D, L


# ---------------------------------------------------------------------------
# Model 1 - LP allocation
# ---------------------------------------------------------------------------
def solve_lp(inp: Inputs, beta: float, demand_mult: float | None = None,
             cancel_mult: float | None = None) -> LPResult:
    dm = inp.demand_mult if demand_mult is None else demand_mult
    cm = inp.cancel_mult if cancel_mult is None else cancel_mult
    p, q, D, L = _vectors(inp, dm, cm)
    C = float(inp.capacity)
    n = len(p)
    if L.sum() > (1 + beta) * C + 1e-9:
        return LPResult(status="Infeasible: contract floors exceed authorised capacity "
                               "- lower the floors or raise the overbooking limit.", ok=False)
    res = linprog(-(p * q), A_ub=np.ones((1, n)), b_ub=[(1 + beta) * C],
                  bounds=list(zip(L, D)), method="highs")
    if res.status != 0:
        return LPResult(status=f"Solver error: {res.message}", ok=False)
    x = res.x
    alloc = pd.DataFrame({
        "Segment": [s.name for s in inp.segments],
        "ADR (EUR)": p.round(2),
        "Show-up rate": q.round(3),
        "Demand / night": D.round(1),
        "Contract floor": L.round(1),
        "Booking limit": x.round(1),
        "Share of limit": (x / max(x.sum(), 1e-9)).round(3),
        "Expected arrivals": (x * q).round(1),
        "Expected revenue (EUR)": (p * q * x).round(0),
        "Value per booking (p*q)": (p * q).round(2),
    })
    return LPResult(status="Optimal", ok=True, allocation=alloc, objective=float(-res.fun),
                    booking_limits=x, total_sold=float(x.sum()),
                    overbooked_rooms=float(x.sum() - C),
                    expected_arrivals=float((x * q).sum()),
                    shadow_capacity=float(-res.ineqlin.marginals[0]))


# ---------------------------------------------------------------------------
# Model 2 - expected outcome with random show-ups
# ---------------------------------------------------------------------------
def evaluate_plan(inp: Inputs, x: np.ndarray, demand_mult: float, cancel_mult: float) -> dict:
    p, q, D, _ = _vectors(inp, demand_mult, cancel_mult)
    y = np.minimum(x, D)
    mu = float((q * y).sum())
    sigma = float(np.sqrt((q * (1 - q) * y).sum()))
    C = float(inp.capacity)
    if sigma < 1e-9:
        walks, empty = max(mu - C, 0.0), max(C - mu, 0.0)
        p_over = float(mu > C)
    else:
        z = (mu - C) / sigma
        walks = (mu - C) * norm.cdf(z) + sigma * norm.pdf(z)
        empty = walks - (mu - C)                      # E[(C-A)+] = E[(A-C)+] - (mu-C)
        p_over = float(norm.cdf(z))
    gross = float((p * q * y).sum())
    revenue = gross - inp.walk_cost * walks
    return {"revenue": revenue, "gross": gross, "arrivals": mu, "sd": sigma,
            "walks": walks, "walk_cost": inp.walk_cost * walks, "empty": empty,
            "p_overflow": p_over, "occupancy": (mu - walks) / C if C else 0.0,
            "revpar": revenue / C if C else 0.0}


# ---------------------------------------------------------------------------
# Model 3 - scenarios, EV, EVPI
# ---------------------------------------------------------------------------
def build_states(mult: dict, probs: dict) -> pd.DataFrame:
    rows = []
    for d, c in product(["Low", "Base", "High"], ["Low", "Base", "High"]):
        rows.append({"State": f"Demand {d} / Cancel {c}", "Demand level": d,
                     "Cancel level": c, "Demand mult": float(mult["demand"][d]),
                     "Cancel mult": float(mult["cancel"][c]),
                     "Probability": probs["demand"][d] * probs["cancel"][c]})
    df = pd.DataFrame(rows)
    df["Probability"] = df["Probability"] / df["Probability"].sum()
    return df


def policy_name(beta: float) -> str:
    return f"Overbook {beta * 100:.0f}%"


def decision_analysis(inp: Inputs, states: pd.DataFrame, policies: list[float],
                      compute_evpi: bool = True) -> dict:
    plans = {}
    for b in policies:
        r = solve_lp(inp, beta=b)
        if r.ok:
            plans[policy_name(b)] = r.booking_limits
    if not plans:
        raise ValueError("No feasible overbooking policy - check contract floors.")
    names = list(plans)
    cols = states["State"].tolist()
    payoff = pd.DataFrame(index=names, columns=cols, dtype=float)
    walks = payoff.copy()
    for name in names:
        for _, st in states.iterrows():
            o = evaluate_plan(inp, plans[name], st["Demand mult"] * inp.demand_mult,
                              st["Cancel mult"] * inp.cancel_mult)
            payoff.at[name, st["State"]] = o["revenue"]
            walks.at[name, st["State"]] = o["walks"]
    pi = states.set_index("State")["Probability"]
    ev = payoff.mul(pi, axis=1).sum(axis=1)
    sd = np.sqrt((payoff.sub(ev, axis=0) ** 2).mul(pi, axis=1).sum(axis=1))
    regret = payoff.max(axis=0) - payoff
    summary = pd.DataFrame({
        "Rooms authorised": pd.Series({k: v.sum() for k, v in plans.items()}),
        "Expected revenue (EV)": ev, "Std. deviation": sd,
        "Worst case": payoff.min(axis=1), "Best case": payoff.max(axis=1),
        "Max regret": regret.max(axis=1),
        "Expected walks": walks.mul(pi, axis=1).sum(axis=1),
    })
    out = {"payoff": payoff, "walks": walks, "regret": regret, "summary": summary,
           "plans": plans, "best_policy": ev.idxmax(), "emv": float(ev.max()),
           "minimax_regret_policy": summary["Max regret"].idxmin(),
           "maximin_policy": summary["Worst case"].idxmax()}
    if compute_evpi:
        grid = np.round(np.arange(0, max(policies) + 1e-9, 0.01), 3)
        perfect, perfect_beta = {}, {}
        for _, st in states.iterrows():
            dm, cm = st["Demand mult"] * inp.demand_mult, st["Cancel mult"] * inp.cancel_mult
            best, best_b = payoff[st["State"]].max(), None
            for b in grid:
                r = solve_lp(inp, beta=b, demand_mult=dm, cancel_mult=cm)
                if r.ok:
                    v = evaluate_plan(inp, r.booking_limits, dm, cm)["revenue"]
                    if v > best:
                        best, best_b = v, b
            perfect[st["State"]] = best
            perfect_beta[st["State"]] = best_b
        perfect = pd.Series(perfect)
        out["perfect"] = perfect
        out["perfect_beta"] = pd.Series(perfect_beta)
        out["ev_wpi"] = float((perfect * pi).sum())
        out["evpi"] = max(out["ev_wpi"] - out["emv"], 0.0)
    return out


# ---------------------------------------------------------------------------
# Model 4 - What-If / sensitivity
# ---------------------------------------------------------------------------
def overbooking_curve(inp: Inputs, states: pd.DataFrame, max_beta: float = 0.5,
                      step: float = 0.01) -> pd.DataFrame:
    pi = states["Probability"].to_numpy()
    rows = []
    for b in np.arange(0, max_beta + 1e-9, step):
        r = solve_lp(inp, beta=b)
        if not r.ok:
            continue
        outs = [evaluate_plan(inp, r.booking_limits, st["Demand mult"] * inp.demand_mult,
                              st["Cancel mult"] * inp.cancel_mult)
                for _, st in states.iterrows()]
        rows.append({"Overbooking %": round(b * 100, 1),
                     "Rooms authorised": r.total_sold,
                     "Expected revenue": float(np.dot(pi, [o["revenue"] for o in outs])),
                     "Expected walks": float(np.dot(pi, [o["walks"] for o in outs])),
                     "Expected empty rooms": float(np.dot(pi, [o["empty"] for o in outs])),
                     "P(overflow)": float(np.dot(pi, [o["p_overflow"] for o in outs]))})
    return pd.DataFrame(rows)


def one_way_curve(inp: Inputs, plans: dict, which: str, lo: float, hi: float,
                  steps: int = 25) -> pd.DataFrame:
    rows = []
    for m in np.linspace(lo, hi, steps):
        dm = inp.demand_mult * (m if which == "demand" else 1.0)
        cm = inp.cancel_mult * (m if which == "cancel" else 1.0)
        row = {"Multiplier": round(float(m), 3)}
        for name, x in plans.items():
            row[name] = evaluate_plan(inp, x, dm, cm)["revenue"]
        rows.append(row)
    return pd.DataFrame(rows)


def tornado(inp: Inputs, states: pd.DataFrame, policies: list[float],
            delta: float = 0.20) -> tuple[pd.DataFrame, float]:
    """Change in EMV (best expected revenue) when each input moves by +/- delta."""
    def emv(i):
        return decision_analysis(i, states, policies, compute_evpi=False)["emv"]
    base = emv(inp)
    tests = {
        "Demand": lambda v: replace(inp, demand_mult=inp.demand_mult * v),
        "Cancellation rate": lambda v: replace(inp, cancel_mult=inp.cancel_mult * v),
        "No-show rate": lambda v: replace(inp, noshow_mult=inp.noshow_mult * v),
        "Room rates (ADR)": lambda v: replace(inp, price_mult=inp.price_mult * v),
        "Walk cost": lambda v: replace(inp, walk_cost=inp.walk_cost * v),
        "Capacity": lambda v: replace(inp, capacity=inp.capacity * v),
    }
    rows = []
    for k, f in tests.items():
        lo, hi = emv(f(1 - delta)) - base, emv(f(1 + delta)) - base
        rows.append({"Parameter": k, "Low (-)": lo, "High (+)": hi, "Swing": abs(hi - lo)})
    return pd.DataFrame(rows).sort_values("Swing"), base
