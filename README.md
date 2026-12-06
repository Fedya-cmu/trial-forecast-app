# CA_1 demand forecasts — trial app

Streamlit prototype for the MLBA final project: 13-week demand forecasts, 80/90/95% ranges and suggested stock levels for the 3,045 products of Walmart store CA_1 (M5 competition data, weekly sales Jan 2011 – May 2016).

**Pages**
- **Product forecast** — pick a product (filter by cluster, category, department); see past sales, the forecast and its ranges, and the stock level for a chosen service level (80–99%). Switch to *Test* to compare the forecast with what actually sold in the last 13 weeks.
- **Cluster overview** — the four selling-behaviour clusters, the model each uses, its accuracy, and how often the ranges held actual sales.
- **Model comparison** — accuracy of all 12 models in each cluster (Croston/SBA, Prophet, naive baselines) against the per-cluster choice.

**Data** — all forecasts, ranges and accuracy figures come from the team notebook (Update 5); files are copied from the team repo `adamyee-cmu/msba-46887-final-project`. The only calculation in the app is the stock level: forecast + the service-level quantile of past errors × the product's recent average weekly sales, rounded up.

**Run locally**
```bash
pip install -r requirements.txt
streamlit run app.py
```
