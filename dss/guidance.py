"""
DECISIONAL GUIDANCE (Silver, 1991)

Silver distinguishes
  * System restrictiveness - which decision processes the DSS allows
    (implemented in the UI: bounded sliders, Guided vs Expert mode, validation below), and
  * Decisional guidance - how the DSS steers the user:
      - informative guidance : explains what a number means (definitions below)
      - suggestive guidance  : recommends an action (recommendation + warnings below)

This module turns model outputs into guidance messages. It holds no data access
and no optimisation code, so the guidance rules can be changed independently.
"""
from __future__ import annotations

# ---------------- informative guidance (definitions shown as tooltips) -------------
DEFINITIONS = {
    "booking_limit": "Maximum number of reservations the hotel should accept from a segment "
                     "for the night. Sum of limits minus capacity = overbooked rooms.",
    "show_rate": "Share of bookings that actually arrive = 1 - cancellation rate - no-show rate.",
    "shadow": "Shadow price (LP dual value): extra expected revenue from authorising ONE more "
              "room at the chosen overbooking level.",
    "walk": "A walked guest holds a booking but finds no room and is relocated to another "
            "hotel. Walk cost = refund + alternative hotel + transport + goodwill.",
    "ev": "Expected Value: probability-weighted average revenue over all demand/cancellation states.",
    "evpi": "Expected Value of Perfect Information: the most the hotel should pay for a perfect "
            "forecast of demand and cancellations (EVwPI - EMV).",
    "regret": "Regret: revenue lost in a state compared with the best policy for that state.",
    "restrictive": "Guided mode keeps every input inside data-validated bounds. Expert mode lets "
                   "you overwrite the segment parameters estimated from the data.",
}


# ---------------- restrictiveness: input validation --------------------------------
def validate_inputs(capacity: float, walk_cost: float, max_adr: float,
                    probs: dict, floors: dict) -> list[tuple[str, str]]:
    msgs = []
    if capacity <= 0:
        msgs.append(("error", "Capacity must be positive."))
    if walk_cost < max_adr:
        msgs.append(("warning", f"Walk cost (EUR {walk_cost:.0f}) is below the highest room rate "
                                f"(EUR {max_adr:.0f}). Walking a guest would then look profitable, "
                                "which is unrealistic. The data-based default is refund (mean ADR) + "
                                "relocation (90th-percentile ADR)."))
    for k, v in probs.items():
        if abs(sum(v.values()) - 1) > 1e-6:
            msgs.append(("info", f"{k.title()} probabilities did not sum to 1 and were normalised."))
    if any(f > 0.5 for f in floors.values()):
        msgs.append(("warning", "Contract floors above 50% of demand strongly restrict the "
                                "optimiser; check the contracts."))
    return msgs


# ---------------- suggestive guidance -------------------------------------------------
def recommendation(best_beta_pct: float, curve_row: dict, capacity: float,
                   lp_alloc, emv: float, evpi: float, ev_best_policy: str,
                   maximin: str, minimax: str) -> dict:
    authorised = capacity * (1 + best_beta_pct / 100)
    lines = [
        f"Accept up to **{authorised:.0f} reservations** for a {capacity:.0f}-room night "
        f"(overbook by **{best_beta_pct:.0f}%**, about {authorised - capacity:.0f} rooms).",
        f"Expected net revenue: **EUR {curve_row['Expected revenue']:,.0f}** with "
        f"{curve_row['Expected walks']:.1f} expected walked guests and "
        f"{curve_row['Expected empty rooms']:.1f} expected empty rooms.",
    ]
    top = lp_alloc.sort_values("Booking limit", ascending=False)
    seg_txt = ", ".join(f"{r['Segment']} {r['Booking limit']:.0f}" for _, r in top.iterrows()
                        if r["Booking limit"] >= 0.5)
    lines.append(f"Booking limits by segment: {seg_txt}.")
    warnings = []
    if curve_row["P(overflow)"] > 0.35:
        warnings.append("High risk: in more than 35% of nights arrivals would exceed capacity. "
                        "Prepare a walk agreement with a partner hotel.")
    if evpi > 0.02 * emv:
        warnings.append(f"EVPI is EUR {evpi:,.0f} per night (>2% of revenue): better demand "
                        "and cancellation forecasting is worth investing in.")
    else:
        warnings.append(f"EVPI is only EUR {evpi:,.0f} per night: extra forecasting effort will "
                        "add little value; the current policy is robust.")
    if len({ev_best_policy, maximin, minimax}) > 1:
        warnings.append(f"Criteria disagree - EV prefers {ev_best_policy}, Maximin prefers "
                        f"{maximin}, Minimax-regret prefers {minimax}. A risk-averse manager "
                        "may choose the more conservative policy.")
    zero = lp_alloc[lp_alloc["Booking limit"] < 0.5]["Segment"].tolist()
    if zero:
        warnings.append(f"The optimiser closes sales for: {', '.join(zero)} (lowest value per "
                        "booking). Consider raising their rates or deposits.")
    return {"lines": lines, "warnings": warnings}
