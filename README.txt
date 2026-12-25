MIS 302 - DECISION SUPPORT SYSTEMS - TERM PROJECT (Group 9)
Hotel Overbooking & Room Allocation DSS (Tourism & Hotel Revenue Management)
===========================================================================

1. WHAT THE SYSTEM DOES
   Helps a hotel revenue manager decide, for a high-demand night,
     (a) how many rooms to overbook, and
     (b) how to allocate the authorised rooms across price segments
         (Direct, Online TA, Offline TA/TO, Corporate, Groups).
   Models: Linear Programming (HiGHS solver), scenario-based Expected Value (EV)
   and Expected Value of Perfect Information (EVPI), What-If / sensitivity analysis.

2. REQUIREMENTS
   * Windows, macOS or Linux
   * Python 3.10 or newer (tested with Python 3.12.10)
   * Internet is NOT needed after the packages are installed.

3. INSTALLATION (one time)
   Open a terminal in this folder and run:
       python -m pip install -r requirements.txt

4. RUNNING THE DSS
       python -m streamlit run app.py

   The browser opens at http://localhost:8501
   The first start takes ~10 seconds: the CSV dataset is loaded into the
   SQLite database data/hotel_dss.db. Later starts are instant.

5. FOLDER STRUCTURE (Sprague & Carlson architecture)
   app.py                 User Interface / Dialog subsystem (Streamlit)
   dss/data_layer.py      Data Management subsystem (CSV -> SQLite, parameter queries,
                          scenario repository)
   dss/model_base.py      Model Base Management subsystem (LP, EV/EVPI, sensitivity)
   dss/guidance.py        Decisional guidance & restrictiveness rules (Silver, 1991)
   data/hotel_bookings.csv  Sample dataset (see section 7)
   tests/test_models.py   Model validation (LP constraints, Monte Carlo check, EVPI)
   tests/test_app.py      Automated UI smoke test (8 input combinations)
   .streamlit/config.toml Theme settings

6. HOW TO USE
   Sidebar  : choose hotel, season, night type, capacity, walk cost, contract floors,
              What-If multipliers and scenario probabilities.
              "Restrictiveness mode" = Guided (data-estimated inputs) or Expert
              (override every segment parameter and scenario multiplier).
   Tab 1    : Intelligence - historical demand, cancellations, segment parameters.
   Tab 2    : Design - LP model, booking limits per segment, shadow price.
   Tab 3    : Choice - payoff matrix, EV, EVPI, Maximin and Minimax-regret.
   Tab 4    : What-If - overbooking curve, one-way sensitivity curves, tornado diagram.
   Tab 5    : Implementation - recommendation, warnings, booking-control table (CSV
              download) and the scenario repository (save / compare scenarios).

7. DATA SOURCE
   Hotel Booking Demand dataset - 119,390 real bookings (2015-2017) of a city hotel
   and a resort hotel in Portugal.
   Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets.
   Data in Brief, 22, 41-49. https://doi.org/10.1016/j.dib.2018.11.126
   File copied from the public TidyTuesday repository (2020-02-11):
   https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11
   (identical to Kaggle "hotel_bookings.csv").

   How every model input is obtained (no invented figures):
   * ADR, cancellation and no-show rates, demand per segment : dataset averages
   * Capacity            : maximum rooms occupied on any night in the dataset
   * Scenario states     : bottom 25% / middle 50% / top 25% of nights (demand) and
                           weeks (cancellation rate); multiplier = group mean / middle mean
   * State probabilities : observed share of nights / weeks in each group
   * Walk cost           : mean ADR (refund) + 90th-percentile ADR (alternative room);
                           cost components per Talluri & van Ryzin (2004), ch. 4
   * Contract floors     : not in the dataset -> optional policy input, default 0
   The same table is shown in the app (Tab 1, "Data sources").

8. TESTS
       python tests/test_models.py
       python tests/test_app.py
