# CA_1 Stock Planner (trial)

Weekly demand forecasts and suggested shelf stock for 3,045 products at Walmart store CA_1
(M5 competition data, weekly sales Jan 2011 - May 2016). MLBA final project, trial version.

Live app: https://trial-forecast-app.streamlit.app

## Pages
- **Plan stock for a product**: pick a product and how often stock should cover demand; get the units
  to keep on the shelf each week, an order quantity if you enter units on hand, a comparison of safety
  levels with an overstock warning, one chart with past sales, an accuracy check on 13 past weeks and
  the next 13 weeks, and a downloadable weekly plan.
- **Product groups**: the four sales-pattern groups, the method each uses and how reliable it is.
- **Forecast accuracy**: every method's scores (MASE, WAPE, bias) by group.
- **Help & FAQ**: quick start, chart guide, FAQ, glossary and limits. A 1-minute tour opens on the
  first visit and can be restarted from the Help button on any page.

## Files
- `app.py`, `.streamlit/config.toml` (theme), `assets/` (tour screenshots)
- `app_forecasts.parquet`, `app_resid_quantiles.parquet`, `app_metrics.csv`, `app_coverage.csv`,
  `app_chosen.csv`: outputs of the team notebook
- `item_clusters.csv`, `item_features.csv`, `weekly_clean.csv` (weekly sales history)

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
