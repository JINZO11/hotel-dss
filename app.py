"""
USER INTERFACE / DIALOG SUBSYSTEM (Sprague & Carlson - UIMS layer)

Hotel Overbooking & Room Allocation DSS
Run:  streamlit run app.py

The UI only collects inputs and displays outputs. All data access is in
dss/data_layer.py, all models are in dss/model_base.py and all guidance rules
are in dss/guidance.py.
"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dss import data_layer as dl
from dss import guidance as gd
from dss import model_base as mb

st.set_page_config(page_title="Hotel Revenue DSS", page_icon="🏨", layout="wide")

COLORS = {"primary": "#1f4e79", "accent": "#c0504d", "good": "#2e7d32", "muted": "#7f8c8d"}


# ------------------------------------------------------------------ data access (cached)
@st.cache_data(show_spinner="Building the hotel database (first run only)...")
def init_db():
    dl.build_database()
    return dl.dataset_overview()


@st.cache_data
def get_params(hotel, months, peak_share):
    return dl.segment_parameters(hotel, list(months), peak_share)


@st.cache_data
def get_capacity(hotel):
    return dl.estimate_capacity(hotel)


@st.cache_data
def get_mult(hotel, months):
    return dl.scenario_multipliers(hotel, list(months))


@st.cache_data
def get_probs(hotel, months):
    return dl.scenario_probabilities(hotel, list(months))


@st.cache_data
def get_walk(hotel, months):
    return dl.walk_cost_estimate(hotel, list(months))


@st.cache_data
def get_series(hotel, months):
    return dl.nightly_series(hotel, list(months))


overview = init_db()

# ------------------------------------------------------------------ sidebar: inputs
st.sidebar.title("🏨 Decision inputs")
hotel = st.sidebar.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
months = st.sidebar.multiselect("Season (arrival months)", dl.MONTHS, default=["July", "August"])
if not months:
    st.sidebar.warning("No month selected - using all months.")
basis = st.sidebar.radio("Night type to plan for", ["Peak nights (busiest 20%)", "Average night"],
                         help="Overbooking matters most on high-demand nights.")
peak_share = 0.2 if basis.startswith("Peak") else None
nights_per_year = 73 if peak_share else 365   # 20% of 365 nights are peak nights
params = get_params(hotel, tuple(months), peak_share)
mult_data = get_mult(hotel, tuple(months))
cap_est = get_capacity(hotel)
prob_data = get_probs(hotel, tuple(months))
walk_est = get_walk(hotel, tuple(months))
avg_adr = sum(p.adr * p.demand for p in params) / max(sum(p.demand for p in params), 1e-9)
max_adr = max(p.adr for p in params)

st.sidebar.subheader("Hotel & policy")
capacity = st.sidebar.number_input("Room capacity (C)", 20, 1000, cap_est,
                                   help=f"Estimated from data: max rooms ever occupied = {cap_est}")
walk_cost = st.sidebar.slider("Walk cost per guest (EUR)", 50, 1000, int(round(walk_est["total"])), step=1,
                              help=gd.DEFINITIONS["walk"] + f" Data-based default: refund €{walk_est['refund']:.0f} "
                                   f"(mean ADR) + relocation €{walk_est['relocate']:.0f} (90th-percentile ADR).")
max_policy = st.sidebar.slider("Highest overbooking policy to evaluate (%)", 20, 100, 60, step=10)
floor_help = "Optional policy input. The dataset contains no contract data, so the default is 0%."
floor_corp = st.sidebar.slider("Corporate contract floor (% of demand)", 0, 60, 0, help=floor_help)
floor_grp = st.sidebar.slider("Groups contract floor (% of demand)", 0, 60, 0, help=floor_help)

st.sidebar.subheader("What-If multipliers")
demand_mult = st.sidebar.slider("Demand", 0.5, 1.5, 1.0, 0.05)
cancel_mult = st.sidebar.slider("Cancellation rate", 0.5, 1.5, 1.0, 0.05)
noshow_mult = st.sidebar.slider("No-show rate", 0.0, 3.0, 1.0, 0.1)
price_mult = st.sidebar.slider("Room rates (ADR)", 0.7, 1.3, 1.0, 0.05)

with st.sidebar.expander("Scenario probabilities"):
    st.caption("Defaults = observed shares of low / normal / high nights (demand) and weeks "
               "(cancellations) in the data. Normalised automatically.")
    c1, c2, c3 = st.columns(3)
    pd_, pc_ = prob_data["demand"], prob_data["cancel"]
    pdl = c1.number_input("D-Low", 0.0, 1.0, pd_["Low"], 0.01)
    pdb = c2.number_input("D-Base", 0.0, 1.0, pd_["Base"], 0.01)
    pdh = c3.number_input("D-High", 0.0, 1.0, pd_["High"], 0.01)
    pcl = c1.number_input("C-Low", 0.0, 1.0, pc_["Low"], 0.01)
    pcb = c2.number_input("C-Base", 0.0, 1.0, pc_["Base"], 0.01)
    pch = c3.number_input("C-High", 0.0, 1.0, pc_["High"], 0.01)
probs_raw = {"demand": {"Low": pdl, "Base": pdb, "High": pdh},
             "cancel": {"Low": pcl, "Base": pcb, "High": pch}}
probs = {k: {kk: vv / max(sum(v.values()), 1e-9) for kk, vv in v.items()} for k, v in probs_raw.items()}

mode = st.sidebar.radio("Restrictiveness mode", ["Guided", "Expert"], help=gd.DEFINITIONS["restrictive"])

# ------------------------------------------------------------------ build model inputs
seg_df = pd.DataFrame([{"Segment": p.segment, "ADR": round(p.adr, 2), "Cancel rate": round(p.cancel_rate, 3),
                        "No-show rate": round(p.noshow_rate, 3), "Demand / night": round(p.demand, 1),
                        "Bookings in data": p.bookings} for p in params])
mult = {k: dict(v) for k, v in mult_data.items()}

st.title("Hotel Overbooking & Room Allocation DSS")
st.caption(f"{hotel} · season: {', '.join(months) if months else 'all months'} · {basis} · "
           "Data: Hotel Booking Demand dataset (Antonio, Almeida & Nunes, 2019)")
if mode == "Expert":
    with st.expander("🛠️ Expert mode: override data-estimated parameters", expanded=True):
        st.caption("System restrictiveness is relaxed: the values below replace the estimates from the data.")
        seg_df = st.data_editor(seg_df, hide_index=True, width="stretch",
                                disabled=["Segment", "Bookings in data"],
                                key=f"seg_{hotel}_{'-'.join(months)}_{peak_share}")
        mdf = pd.DataFrame(mult).T[["Low", "Base", "High"]]
        mdf.index = ["Demand multiplier", "Cancellation multiplier"]
        mdf = st.data_editor(mdf, width="stretch", key=f"mult_{hotel}_{'-'.join(months)}")
        mult = {"demand": mdf.iloc[0].to_dict(), "cancel": mdf.iloc[1].to_dict()}

floors = {"Corporate": floor_corp / 100, "Groups": floor_grp / 100}
segments = [mb.Segment(r["Segment"], float(r["ADR"]), float(r["Cancel rate"]), float(r["No-show rate"]),
                       float(r["Demand / night"]), floors.get(r["Segment"], 0.0)) for _, r in seg_df.iterrows()]
inp = mb.Inputs(segments, float(capacity), float(walk_cost), demand_mult, cancel_mult, noshow_mult, price_mult)
policies = [round(b, 2) for b in np.arange(0, max_policy / 100 + 1e-9, 0.10)]
states = mb.build_states(mult, probs)

for level, msg in gd.validate_inputs(capacity, walk_cost, max_adr * price_mult, probs_raw, floors):
    getattr(st.sidebar, level)(msg)

# ------------------------------------------------------------------ run models
try:
    da = mb.decision_analysis(inp, states, policies)
except ValueError as e:
    st.error(str(e))
    st.stop()
curve = mb.overbooking_curve(inp, states, max_beta=max_policy / 100, step=0.01)
best_row = curve.loc[curve["Expected revenue"].idxmax()]
best_beta = float(best_row["Overbooking %"])

# ------------------------------------------------------------------ header KPIs
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Recommended overbooking", f"{best_beta:.0f}%", f"{capacity * best_beta / 100:.0f} rooms")
k2.metric("Expected net revenue / night", f"€{best_row['Expected revenue']:,.0f}")
k3.metric("Expected walked guests", f"{best_row['Expected walks']:.2f}")
k4.metric("EMV (best policy)", f"€{da['emv']:,.0f}", da["best_policy"])
k5.metric("EVPI", f"€{da['evpi']:,.0f}", help=gd.DEFINITIONS["evpi"])

tab1, tab2, tab3, tab4, tab5 = st.tabs(["1 · Intelligence: Data", "2 · Design: LP Model",
                                        "3 · Choice: EV & EVPI", "4 · What-If Analysis",
                                        "5 · Implementation: Recommendation"])

# ------------------------------------------------------------------ TAB 1 intelligence
with tab1:
    st.subheader("Problem identification from historical bookings")
    st.markdown("""**Decision problem:** how many reservations to accept beyond physical capacity
(overbooking) and how to split them between price segments, given that a large share of bookings
is cancelled or never shows up. **Decision makers:** revenue manager / front-office manager.
**Level:** managerial (tactical) control · **Structure:** semi-structured (Gorry & Scott-Morton).""")
    s = get_series(hotel, tuple(months))
    s["stay_date"] = pd.to_datetime(s["stay_date"])
    # re-index to every calendar day so that gaps between seasons are not drawn as lines
    s = s.set_index("stay_date").reindex(pd.date_range(s["stay_date"].min(), s["stay_date"].max()))
    s = s.rename_axis("stay_date").reset_index()
    fig = go.Figure()
    fig.add_scatter(x=s["stay_date"], y=s["requested"], name="Rooms requested (incl. cancelled)",
                    line=dict(color=COLORS["primary"], width=1))
    fig.add_scatter(x=s["stay_date"], y=s["occupied"], name="Rooms actually occupied",
                    line=dict(color=COLORS["good"], width=1))
    fig.add_hline(y=capacity, line_dash="dash", line_color=COLORS["accent"],
                  annotation_text=f"Capacity {capacity}")
    fig.update_layout(height=360, margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.1),
                      yaxis_title="Rooms per night")
    st.plotly_chart(fig, width="stretch")
    st.caption("Requested rooms regularly exceed capacity while occupied rooms stay below it: "
               "cancellations and no-shows leave rooms empty - the opportunity for overbooking.")
    c1, c2 = st.columns([3, 2])
    c1.markdown("**Segment parameters estimated from the data (selected hotel & season)**")
    show = seg_df.copy()
    show["Show-up rate"] = (1 - show["Cancel rate"] - show["No-show rate"]).round(3)
    c1.dataframe(show, hide_index=True, width="stretch")
    fig2 = px.bar(show, x="Segment", y=["Cancel rate", "No-show rate"], barmode="stack",
                  color_discrete_sequence=[COLORS["accent"], COLORS["muted"]],
                  title="Cancellation & no-show rate by segment")
    fig2.update_layout(height=300, margin=dict(t=40, b=10), yaxis_tickformat=".0%")
    c2.plotly_chart(fig2, width="stretch")
    with st.expander("📚 Data sources & how every input is obtained", expanded=False):
        st.markdown(f"""
| Input | Value used | Source |
|---|---|---|
| Bookings, ADR, segment, cancellations, no-shows | {int(overview['bookings'].sum()):,} bookings | Hotel Booking Demand dataset - Antonio, de Almeida & Nunes (2019), *Data in Brief* 22, 41-49, doi:10.1016/j.dib.2018.11.126 |
| ADR, cancellation & no-show rate per segment | Tab 1 table | Averages of the dataset for the selected hotel & months |
| Demand per segment D_s | Tab 1 table | Mean rooms requested per night (incl. later cancelled) on the selected nights |
| Capacity C | {cap_est} rooms | Maximum rooms occupied on any night in the data (occupancy plateaus there) |
| Demand / cancellation states | Low {mult_data['demand']['Low']:.2f} / High {mult_data['demand']['High']:.2f} · Low {mult_data['cancel']['Low']:.2f} / High {mult_data['cancel']['High']:.2f} | Mean of the bottom 25% / top 25% of nights (demand) and weeks (cancellation rate) ÷ mean of the middle 50% |
| State probabilities | demand {prob_data['demand']['Low']:.2f}/{prob_data['demand']['Base']:.2f}/{prob_data['demand']['High']:.2f} | Observed share of nights / weeks in each state |
| Walk cost w | €{walk_est['total']:.0f} | Refund (mean ADR €{walk_est['refund']:.0f}) + relocation (90th-percentile ADR €{walk_est['relocate']:.0f}); cost components follow Talluri & van Ryzin (2004, ch. 4) |
| Contract floors | 0% | Not in the dataset - optional policy input |
""")
    with st.expander("Whole dataset overview (both hotels)"):
        st.dataframe(overview, hide_index=True, width="stretch")

# ------------------------------------------------------------------ TAB 2 design (LP)
with tab2:
    st.subheader("Linear programming model: room allocation across price segments")
    st.latex(r"\max Z=\sum_{s} p_s\,q_s\,x_s \quad \text{s.t.}\quad \sum_s x_s \le (1+\beta)\,C,"
             r"\qquad L_s \le x_s \le D_s")
    st.caption("x = booking limit, p = ADR, q = show-up rate, C = capacity, β = overbooking ratio, "
               "D = segment demand, L = contract floor. Solver: HiGHS (scipy.optimize.linprog).")
    beta_ui = st.slider("Overbooking level β to solve (%)", 0, int(max_policy), int(round(best_beta)), 1,
                        help="Defaults to the recommended level from the What-If curve.")
    lp = mb.solve_lp(inp, beta_ui / 100)
    if not lp.ok:
        st.error(lp.status)
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Objective Z (expected gross revenue)", f"€{lp.objective:,.0f}")
        m2.metric("Rooms authorised", f"{lp.total_sold:.0f}", f"+{lp.overbooked_rooms:.0f} over capacity")
        m3.metric("Expected arrivals", f"{lp.expected_arrivals:.1f}", f"capacity {capacity}")
        m4.metric("Shadow price of capacity", f"€{lp.shadow_capacity:,.2f}", help=gd.DEFINITIONS["shadow"])
        c1, c2 = st.columns([3, 2])
        c1.dataframe(lp.allocation, hide_index=True, width="stretch")
        fig = px.bar(lp.allocation, x="Segment", y=["Booking limit", "Demand / night"], barmode="group",
                     color_discrete_sequence=[COLORS["primary"], "#b0c4de"], title="Booking limit vs demand")
        fig.update_layout(height=320, margin=dict(t=40, b=10))
        c2.plotly_chart(fig, width="stretch")
        ev_lp = mb.evaluate_plan(inp, lp.booking_limits, demand_mult, cancel_mult)
        st.info(f"Base scenario check - with random show-ups (normal approximation) this plan gives expected net revenue "
                f"€{ev_lp['revenue']:,.0f}, {ev_lp['walks']:.2f} expected walks (cost €{ev_lp['walk_cost']:,.0f}), "
                f"{ev_lp['empty']:.1f} expected empty rooms and P(arrivals > capacity) = {ev_lp['p_overflow']:.1%}.")

# ------------------------------------------------------------------ TAB 3 choice (EV/EVPI)
with tab3:
    st.subheader("Decision under risk: scenario payoff table, EV and EVPI")
    c1, c2 = st.columns([2, 3])
    c1.markdown("**States of nature**")
    c1.dataframe(states[["State", "Demand mult", "Cancel mult", "Probability"]].round(3),
                 hide_index=True, width="stretch")
    pay = da["payoff"].round(0)
    fig = px.imshow(pay, text_auto=",.0f", aspect="auto", color_continuous_scale="Blues",
                    title="Payoff matrix R(a,k): expected net revenue (€)")
    fig.update_layout(height=380, margin=dict(t=40, b=10))
    c2.plotly_chart(fig, width="stretch")
    st.markdown("**Policy comparison**")
    summ = da["summary"].copy()
    st.dataframe(summ.style.format("{:,.1f}").highlight_max(subset=["Expected revenue (EV)"], color="#c8e6c9"),
                 width="stretch")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("EMV = max EV", f"€{da['emv']:,.0f}", da["best_policy"], help=gd.DEFINITIONS["ev"])
    m2.metric("EV with perfect information", f"€{da['ev_wpi']:,.0f}")
    m3.metric("EVPI", f"€{da['evpi']:,.0f}", f"€{da['evpi'] * nights_per_year:,.0f} per year ({nights_per_year} nights)", help=gd.DEFINITIONS["evpi"])
    m4.metric("Maximin choice", da["maximin_policy"], f"Minimax regret: {da['minimax_regret_policy']}",
              delta_color="off", help=gd.DEFINITIONS["regret"])
    fig = go.Figure()
    fig.add_bar(x=summ.index, y=summ["Expected revenue (EV)"], name="EV", marker_color=COLORS["primary"],
                error_y=dict(type="data", array=summ["Std. deviation"], color=COLORS["muted"]))
    fig.update_layout(title="Expected revenue ± 1 standard deviation by policy", height=330,
                      margin=dict(t=40, b=10), yaxis_title="€ per night")
    st.plotly_chart(fig, width="stretch")
    with st.expander("Regret table and perfect-information payoffs"):
        st.dataframe(da["regret"].round(0), width="stretch")
        st.dataframe(pd.DataFrame({"Best revenue if state known": da["perfect"].round(0),
                                   "Probability": states.set_index("State")["Probability"].round(3)}),
                     width="stretch")

# ------------------------------------------------------------------ TAB 4 what-if
with tab4:
    st.subheader("What-If & sensitivity analysis")
    st.caption("Every chart reacts to the sidebar sliders (demand, cancellations, no-shows, rates, "
               "walk cost, capacity).")
    fig = go.Figure()
    fig.add_scatter(x=curve["Overbooking %"], y=curve["Expected revenue"], name="Expected net revenue (€)",
                    line=dict(color=COLORS["primary"], width=3))
    fig.add_scatter(x=curve["Overbooking %"], y=curve["Expected walks"], name="Expected walks",
                    yaxis="y2", line=dict(color=COLORS["accent"], dash="dot"))
    fig.add_scatter(x=curve["Overbooking %"], y=curve["Expected empty rooms"], name="Expected empty rooms",
                    yaxis="y2", line=dict(color=COLORS["muted"], dash="dash"))
    fig.add_vline(x=best_beta, line_color=COLORS["good"], annotation_text=f"optimum {best_beta:.0f}%")
    fig.update_layout(title="Expected revenue vs overbooking level (EV over all scenarios)", height=400,
                      xaxis_title="Overbooking % of capacity", yaxis_title="€ per night",
                      yaxis2=dict(title="Rooms", overlaying="y", side="right"),
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    sel = {k: v for k, v in da["plans"].items()}
    cc = mb.one_way_curve(inp, sel, "cancel", 0.5, 1.5)
    fig = px.line(cc, x="Multiplier", y=list(sel), title="Revenue vs cancellation-rate multiplier")
    fig.update_layout(height=350, yaxis_title="€", legend_title="Policy", margin=dict(t=40))
    c1.plotly_chart(fig, width="stretch")
    dc = mb.one_way_curve(inp, sel, "demand", 0.5, 1.5)
    fig = px.line(dc, x="Multiplier", y=list(sel), title="Revenue vs demand multiplier")
    fig.update_layout(height=350, yaxis_title="€", legend_title="Policy", margin=dict(t=40))
    c2.plotly_chart(fig, width="stretch")
    delta = st.select_slider("Tornado: change applied to each input", [0.1, 0.2, 0.3], value=0.2,
                             format_func=lambda v: f"±{int(v * 100)}%")
    tor, base = mb.tornado(inp, states, policies, delta)
    fig = go.Figure()
    fig.add_bar(y=tor["Parameter"], x=tor["Low (-)"], orientation="h", name=f"-{int(delta*100)}%",
                marker_color=COLORS["accent"])
    fig.add_bar(y=tor["Parameter"], x=tor["High (+)"], orientation="h", name=f"+{int(delta*100)}%",
                marker_color=COLORS["primary"])
    fig.update_layout(barmode="overlay", title=f"Tornado diagram: change in EMV (base €{base:,.0f})",
                      height=360, xaxis_title="Change in best expected revenue (€)", margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ TAB 5 implementation
with tab5:
    st.subheader("Recommendation for the revenue manager")
    lp_best = mb.solve_lp(inp, best_beta / 100)
    rec = gd.recommendation(best_beta, best_row.to_dict(), capacity, lp_best.allocation, da["emv"],
                            da["evpi"], da["best_policy"], da["maximin_policy"], da["minimax_regret_policy"])
    st.success("\n\n".join(rec["lines"]))
    if best_beta >= max_policy:
        rec["warnings"].insert(0, "The optimum lies at the edge of the evaluated range - raise "
                                  "'Highest overbooking policy to evaluate' in the sidebar.")
    for w in rec["warnings"]:
        st.warning(w)
    st.markdown("**Booking-control table to load into the property management system**")
    ctl = lp_best.allocation[["Segment", "ADR (EUR)", "Booking limit", "Expected arrivals"]].copy()
    ctl["Booking limit"] = np.floor(ctl["Booking limit"] + 1e-6).astype(int)
    ctl["Action"] = np.where(ctl["Booking limit"] == 0, "Close sales", "Open until limit reached")
    st.dataframe(ctl, hide_index=True, width="stretch")
    base_rev = curve.loc[curve["Overbooking %"] == 0, "Expected revenue"].iloc[0]
    gain = best_row["Expected revenue"] - base_rev
    c1, c2, c3 = st.columns(3)
    c1.metric("Gain vs no overbooking / night", f"€{gain:,.0f}")
    c2.metric(f"Gain per year ({nights_per_year} such nights)", f"€{gain * nights_per_year:,.0f}")
    c3.metric("RevPAR at recommendation", f"€{best_row['Expected revenue'] / capacity:,.2f}")
    st.download_button("⬇️ Download booking-control table (CSV)", ctl.to_csv(index=False),
                       file_name="booking_limits.csv", mime="text/csv")
    st.divider()
    st.markdown("**Scenario repository** (stored in the SQLite database)")
    name = st.text_input("Scenario name", value=f"{hotel} {best_beta:.0f}% overbooking")
    if st.button("💾 Save this scenario"):
        dl.save_scenario(name, hotel, months,
                         {"capacity": capacity, "walk_cost": walk_cost, "demand_mult": demand_mult,
                          "cancel_mult": cancel_mult, "noshow_mult": noshow_mult, "price_mult": price_mult,
                          "probs": probs, "basis": basis},
                         {"recommended_overbooking_pct": best_beta,
                          "expected_revenue": round(float(best_row["Expected revenue"]), 2),
                          "emv": round(da["emv"], 2), "evpi": round(da["evpi"], 2)})
        st.toast("Scenario saved")
    saved = dl.load_scenarios()
    if len(saved):
        res = saved["result_json"].apply(json.loads).apply(pd.Series)
        st.dataframe(pd.concat([saved[["id", "saved_at", "name", "hotel", "months"]], res], axis=1),
                     hide_index=True, width="stretch")
    else:
        st.caption("No saved scenarios yet.")
