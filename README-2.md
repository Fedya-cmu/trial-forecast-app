# CA_1 Stock Planner: M5 weekly demand forecasting

A Streamlit app that suggests how many units of each product to keep on the shelf each week at Walmart store **CA_1**, based on a 13-week sales forecast, a likely range for sales, and a service level the user picks.

**Live app:** https://trial-forecast-app.streamlit.app/

## How it works

1. **Weekly sales.** Daily M5 sales for CA_1 (3,045 products, January 2011 to May 2016) are summed to 277 weeks. Weeks before a product launched are left out.
2. **Clusters.** Products are grouped into four clusters by selling behaviour (volume, share of zero-sales weeks, gaps between sales, variability, seasonality, trend) with k-means.
3. **Models.** Each product is forecast on its own, but each cluster gets its own model. Twelve options were tested: naive, seasonal naive, Croston and SBA (each with smoothing α = 0.05, 0.1, 0.2, 0.3), and Prophet with and without yearly seasonality. Each cluster uses the option with the lowest error (MASE) over four earlier quarters.
4. **Test.** The choice is checked on the last 13 weeks of data (20 Feb to 14 May 2016), which the models never saw.
5. **Ranges and stock levels.** Ranges come from past forecast errors, scaled by each product's typical week-to-week change in sales and pooled within each cluster's four volume bands. Stock level = forecast + the service-level quantile of those errors, rounded up.
6. **App.** The app reads the saved outputs and never fits a model. The only calculation it does is the stock level for the service level the user picks.

## The four clusters

Each product belongs to one of four clusters, based on how it sold over its whole history.

| Cluster | Products | Definition |
|---|---|---|
| Fast, steady sellers | 955 | Sell a lot every week and almost never have a week with no sales. The size of weekly sales varies the least. |
| Steady mid-volume sellers | 1,239 | Sell a moderate amount in most weeks, with little variability and no real seasonal pattern. |
| Lumpy, seasonal sellers | 374 | Sales jump around from week to week (the most variable sale sizes) and follow the strongest yearly pattern. |
| Slow, intermittent sellers | 477 | Sell a little, with no sales in about half of all weeks and typically about two weeks between sales. |

## Results

| Cluster | Products | Model used |
|---|---|---|
| Steady mid-volume sellers | 1,239 | SBA |
| Fast, steady sellers | 955 | SBA |
| Slow, intermittent sellers | 477 | Naive (repeat last week) |
| Lumpy, seasonal sellers | 374 | SBA |

- **Choosing per cluster beat one model for everything** on the test quarter: MASE 1.064 vs. 1.081 and WAPE 43.1% vs. 44.8%, compared with the best single model (also picked on the earlier quarters).
- **Croston/SBA beat Prophet in every cluster.** Prophet did better without yearly seasonality than with it.
- **Ranges held on the test quarter.** In every cluster, 80% ranges contained 80–84% of actual weeks, 90% ranges 91–92%, and 95% ranges about 96%.
- **The forecasts under-forecast total sales by 10%** on the test quarter (28% for lumpy sellers, 25% for slow sellers).

## Repo contents

| File | What it is |
|---|---|
| `.streamlit/` | App theme (`config.toml`) |
| `assets/` | Screenshots used by the app's first-visit tour, one WebP image per tour step. If an image is missing, that tour step shows text only. |
| `app.py` | The Streamlit app |
| `requirements.txt` | Packages the app needs |
| `app_forecasts.parquet` | Test and future forecasts per product, with 80/90/95% ranges, cluster and volume band |
| `app_resid_quantiles.parquet` | Past forecast errors as quantiles, per model, cluster and volume band (for stock levels) |
| `app_chosen.csv` | Model chosen for each cluster |
| `app_metrics.csv` | Accuracy (MASE, WAPE, bias) of every model in every cluster, earlier quarters and test |
| `app_coverage.csv` | How often the ranges contained actual sales on the test quarter, per cluster |
| `weekly_clean.csv` | Weekly sales per product (the app's sales history) |
| `item_clusters.csv`, `item_features.csv` | Each product's cluster and the selling-behaviour measures behind it |

The pipeline notebook (`Update_5.ipynb`) and the M5 store data (`CA_1.parquet` … `WI_3.parquet`, one file per store) are in the team data repo, [adamyee-cmu/msba-46887-final-project](https://github.com/adamyee-cmu/msba-46887-final-project). The data files in this repo are that notebook's outputs.

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects all the data files in the same folder as `app.py`. Prophet is not needed to run the app.

## Rerun the pipeline

1. Open `Model Notebook.ipynb` in Google Colab and choose **Runtime → Run all**. It downloads `CA_1.parquet` from that repo.
2. The first run can take up to 30 minutes, mostly Prophet. The validation and test forecasts are saved to `val_forecasts.parquet` and `test_forecasts.parquet`, so later runs take about a minute as long as those files are in the session. Delete them if the data or models change.
3. The last cell downloads the output files. Replace the matching files in this repo. The app picks up the new numbers with no code changes, as long as the column names stay the same.

## Using the store data

The store files are in the team data repo. Each has one row per product per day, with calendar information and that week's price. One store loads comfortably in Colab:

```python
import pandas as pd
df = pd.read_parquet("CA_1.parquet")   # ~5.9M rows
```

Main columns: `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `d` (day 1–1941), `date`, `wm_yr_wk` (Walmart week), `weekday`, `month`, `year`, `event_name_1`/`event_type_1`, `event_name_2`/`event_type_2`, `snap` (SNAP day in that store's state), `sales` (units sold) and `sell_price` (blank before a product first went on sale).

## Limitations

- **One store.** Results are for CA_1 only.
- **Flat forecasts.** No seasonality: Prophet's yearly pattern made forecasts less accurate, so holidays and promotions are not anticipated.
- **Slow and lumpy sellers are a rough guide.** Their sales are hard to predict and their ranges are wide.
- **Weak cluster separation.** The four clusters overlap; products near a boundary could fit another cluster.
- **No inventory feed.** Stock levels and order suggestions are based on the forecast alone, with no deliveries, lead times or case packs.
- **High service levels.** Above about 95%, stock levels rest on a few extreme past weeks.

## Next steps

Add deliveries, lead times and case packs; choose the service level from holding and stockout costs; monitor range coverage as new weeks come in; extend to more stores.

## Data

[M5 Forecasting competition](https://www.kaggle.com/c/m5-forecasting-accuracy) (Walmart unit sales, 2011–2016), public data from Kaggle.
