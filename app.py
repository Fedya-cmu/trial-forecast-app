"""Weekly demand forecasts and stock levels for Walmart store CA_1 (M5 data).

Trial version of the MLBA final-project app. Every forecast, range and accuracy
number comes from the team notebook (Update 5); the only calculation done here
is the stock level for the service level the user picks.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='CA_1 Demand Forecasts', layout='wide')

CLUSTER_ORDER = ['Fast, steady sellers', 'Steady mid-volume sellers',
                 'Lumpy, seasonal sellers', 'Slow, intermittent sellers']
CLUSTER_NOTE = {
    'Fast, steady sellers': 'High weekly volume, almost never a zero week.',
    'Steady mid-volume sellers': 'Moderate volume, sells most weeks, little seasonality.',
    'Lumpy, seasonal sellers': 'Sale sizes vary a lot and follow a yearly pattern.',
    'Slow, intermittent sellers': 'Low volume, about half of weeks have no sales.',
}
WINDOW_DATES = {'test': '20 Feb - 14 May 2016', 'future': '21 May - 13 Aug 2016'}


def model_name(config):
    if config == 'naive':
        return 'Naive (repeat last week)'
    if config == 'seasonal_naive':
        return 'Seasonal naive (same week last year)'
    if config == 'prophet_yearly':
        return 'Prophet, yearly seasonality'
    if config == 'prophet_flat':
        return 'Prophet, no seasonality'
    if config == 'per-cluster choice':
        return 'Per-cluster choice (used in app)'
    kind, alpha = config.split('_a')
    return f"{'SBA' if kind == 'sba' else 'Croston'} (alpha {alpha})"


def model_family(config):
    if config.startswith(('sba', 'croston')):
        return 'Croston / SBA'
    if config.startswith('prophet'):
        return 'Prophet'
    if config == 'per-cluster choice':
        return 'Per-cluster choice'
    return 'Naive baselines'


# ---------------- data ----------------
@st.cache_data
def load_data():
    fc = pd.read_parquet('app_forecasts.parquet')
    qt = pd.read_parquet('app_resid_quantiles.parquet')
    hist = pd.read_csv('weekly_clean.csv', usecols=['item_id', 'week_start', 'sales'],
                       parse_dates=['week_start'])
    metrics = pd.read_csv('app_metrics.csv')
    coverage = pd.read_csv('app_coverage.csv')
    chosen = pd.read_csv('app_chosen.csv')
    clusters = pd.read_csv('item_clusters.csv')
    features = pd.read_csv('item_features.csv')
    items = clusters[['item_id', 'cluster_name']].copy()
    items['category'] = items['item_id'].str.split('_').str[0]
    items['department'] = items['item_id'].str.rsplit('_', n=1).str[0]
    return fc, qt, hist, metrics, coverage, chosen, clusters, features, items


def error_quantile(qt, window, config, cluster, service):
    """Service-level quantile of past (actual - forecast) / scale for this model and cluster."""
    q = qt[(qt['window'] == window) & (qt['config'] == config) & (qt['cluster_name'] == cluster)]
    return float(np.interp(service, q['q'], q['value']))


def stock_levels(rows, qt, window, service):
    """Stock = forecast + service-level error quantile x item scale, rounded up, never below 0."""
    v = error_quantile(qt, window, rows['config'].iloc[0], rows['cluster_name'].iloc[0], service)
    return np.ceil(np.maximum(rows['forecast'] + v * rows['scale'], 0)).astype(int)


@st.cache_data
def stock_hit_rate(service):
    """Share of test weeks, per cluster, where actual sales were at or below the stock level.
    Test-period error quantiles come from earlier (validation) quarters, so this is out of sample."""
    fc, qt = load_data()[:2]
    test = fc[fc['window'] == 'test'].copy()
    qv = (qt[qt['window'] == 'test'].groupby(['config', 'cluster_name'])
          .apply(lambda g: np.interp(service, g['q'], g['value']), include_groups=False)
          .rename('qv').reset_index())
    test = test.merge(qv, on=['config', 'cluster_name'])
    test['stock'] = np.ceil(np.maximum(test['forecast'] + test['qv'] * test['scale'], 0))
    return (test['actual'] <= test['stock']).groupby(test['cluster_name']).mean()


fc, qt, hist, metrics, coverage, chosen, clusters, features, items = load_data()


# ---------------- page 1: product forecast ----------------
def product_page():
    st.title('Product forecast')
    st.caption('Walmart store CA_1, weekly unit sales. Pick a product to see its 13-week '
               'forecast, the likely range, and how much stock to plan for.')

    f1, f2, f3 = st.columns(3)
    cl = f1.selectbox('Cluster', ['All'] + CLUSTER_ORDER)
    pool = items if cl == 'All' else items[items['cluster_name'] == cl]
    cat = f2.selectbox('Category', ['All'] + sorted(pool['category'].unique()))
    pool = pool if cat == 'All' else pool[pool['category'] == cat]
    dep = f3.selectbox('Department', ['All'] + sorted(pool['department'].unique()))
    pool = pool if dep == 'All' else pool[pool['department'] == dep]
    options = sorted(pool['item_id'])
    default = options.index('FOODS_3_586') if 'FOODS_3_586' in options else 0
    item = st.selectbox(f'Product ({len(options):,} match)', options, index=default)

    c1, c2 = st.columns([1, 2])
    period = c1.radio('Period', ['Future', 'Test'], horizontal=True,
                      help='Future: the forecast for the next 13 weeks. '
                           'Test: the last 13 weeks of data, forecast vs. what actually sold.')
    service = c2.slider('Service level (%)', 80, 99, 95,
                        help='Chance that demand in a week is at or below the suggested stock.') / 100
    window = period.lower()

    rows = fc[(fc['item_id'] == item) & (fc['window'] == window)].sort_values('h').copy()
    cluster, config = rows['cluster_name'].iloc[0], rows['config'].iloc[0]
    rows['stock'] = stock_levels(rows, qt, window, service)
    start = rows['week_start'].min()
    past = hist[(hist['item_id'] == item) & (hist['week_start'] < start)
                & (hist['week_start'] >= start - pd.Timedelta(weeks=52))]

    # headline numbers
    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Forecast, 13 weeks', f"{rows['forecast'].sum():,.0f} units")
    lo, hi = int(rows['stock'].min()), int(rows['stock'].max())
    k2.metric(f'Stock per week at {service:.0%}', f'{lo:,} units' if lo == hi else f'{lo:,}-{hi:,} units',
              help='Units to have on hand each week so that weekly demand is covered with this '
                   'probability. Weekly levels should not be added up to plan a whole quarter.')
    if window == 'test':
        k3.metric('Actually sold', f"{rows['actual'].sum():,.0f} units")
        covered = int((rows['actual'] <= rows['stock']).sum())
        k4.metric('Weeks covered by stock', f'{covered} of 13')
    else:
        k3.metric('Last 13 weeks sold', f"{past.tail(13)['sales'].sum():,.0f} units")
        k4.metric('Model', model_name(config).split(' (')[0],
                  help=model_name(config))

    # chart: history, forecast, 80% and 95% ranges (+ actuals in test)
    base = alt.Chart(rows).encode(x=alt.X('week_start:T', title=None))
    band95 = base.mark_area(opacity=0.18, color='#4C78A8').encode(
        y='lo_95:Q', y2='hi_95:Q', tooltip=[alt.Tooltip('week_start:T', title='Week'),
                                            alt.Tooltip('lo_95:Q', format='.0f', title='95% low'),
                                            alt.Tooltip('hi_95:Q', format='.0f', title='95% high')])
    band80 = base.mark_area(opacity=0.35, color='#4C78A8').encode(y='lo_80:Q', y2='hi_80:Q')
    line_fc = base.mark_line(color='#1F4E79', strokeWidth=2.5).encode(
        y=alt.Y('forecast:Q', title='Units per week'),
        tooltip=[alt.Tooltip('week_start:T', title='Week'),
                 alt.Tooltip('forecast:Q', format='.1f', title='Forecast')])
    line_hist = alt.Chart(past).mark_line(color='#555555').encode(
        x='week_start:T', y='sales:Q',
        tooltip=[alt.Tooltip('week_start:T', title='Week'), alt.Tooltip('sales:Q', title='Sold')])
    layers = [band95, band80, line_hist, line_fc]
    if window == 'test':
        layers.append(base.mark_line(color='#E45756', point=True).encode(
            y='actual:Q', tooltip=[alt.Tooltip('week_start:T', title='Week'),
                                   alt.Tooltip('actual:Q', title='Actually sold')]))
    st.altair_chart(alt.layer(*layers).properties(height=360), use_container_width=True)
    legend = ('Grey: past sales. Dark blue: forecast. Shaded: 80% range (darker) and 95% range (lighter).'
              + (' Red: what actually sold.' if window == 'test' else ''))
    st.caption(f'{legend} Forecast weeks: {WINDOW_DATES[window]}.')

    # cluster note
    hit = stock_hit_rate(service).get(cluster)
    cov = coverage[coverage['cluster_name'] == cluster].set_index('level')['coverage']
    st.info(f'**{item}** is in the **{cluster}** cluster ({CLUSTER_NOTE[cluster].lower()}) '
            f'and is forecast with **{model_name(config)}**. '
            f'In the test quarter, for this cluster, the 80% range held actual sales in '
            f'{cov[0.8]:.0%} of weeks and the 95% range in {cov[0.95]:.0%}; a stock level at '
            f'{service:.0%} covered demand in {hit:.0%} of weeks.')

    # stock table
    table = pd.DataFrame({
        'Week starting': rows['week_start'].dt.strftime('%d %b %Y'),
        'Forecast': rows['forecast'].round(1),
        '80% range': rows['lo_80'].round(0).astype(int).astype(str) + ' - '
                     + rows['hi_80'].round(0).astype(int).astype(str),
        '95% range': rows['lo_95'].round(0).astype(int).astype(str) + ' - '
                     + rows['hi_95'].round(0).astype(int).astype(str),
        f'Stock at {service:.0%}': rows['stock'],
    })
    if window == 'test':
        table['Actually sold'] = rows['actual'].astype(int).values
        table['Enough stock?'] = np.where(rows['actual'] <= rows['stock'], 'Yes', 'No')
    st.subheader('Suggested stock by week')
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button('Download this table (CSV)', table.to_csv(index=False),
                       f'{item}_{window}_stock_{int(service * 100)}.csv', 'text/csv')
    st.caption('Stock level = forecast + the service-level quantile of this model\'s past '
               'forecast errors in this cluster x the product\'s recent average weekly sales, '
               'rounded up. It is a forecast-based suggestion: it does not know current inventory, '
               'lead times or case sizes.')


# ---------------- page 2: cluster overview ----------------
def cluster_page():
    st.title('Cluster overview')
    st.caption('Each product belongs to one of four selling-behaviour clusters. The model '
               'for each cluster was chosen on accuracy over four past quarters (validation), '
               'then checked on the last 13 weeks of data (test).')

    counts = clusters['cluster_name'].value_counts()
    test_choice = metrics[(metrics['window'] == 'test') & (metrics['config'] == 'per-cluster choice')]
    prof = features.groupby('cluster_name')[['avg_sales', 'zero_share', 'seasonality']].mean()
    rows = []
    for c in CLUSTER_ORDER:
        m = test_choice[test_choice['cluster_name'] == c].iloc[0]
        ch = chosen[chosen['cluster_name'] == c].iloc[0]
        rows.append({'Cluster': c, 'Products': int(counts[c]),
                     'Avg weekly sales': round(prof.loc[c, 'avg_sales'], 1),
                     'Share of zero weeks': f"{prof.loc[c, 'zero_share']:.0%}",
                     'Model used': model_name(ch['chosen']),
                     'Validation MASE': round(ch['val_MASE'], 3),
                     'Test MASE': round(m['MASE'], 3), 'Test WAPE': f"{m['WAPE']:.0%}",
                     'Test bias': f"{m['bias']:+.0%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown('\n'.join(f'- **{c}**: {CLUSTER_NOTE[c]}' for c in CLUSTER_ORDER))
    st.caption('MASE: error relative to a naive baseline\'s typical weekly change (lower is '
               'better; below 1 beats it). WAPE: total absolute error / total sales. '
               'Bias: total (forecast - actual) / total sales; negative means under-forecasting.')

    st.subheader('Can a planner trust the ranges?')
    st.write('Share of test weeks whose actual sales fell inside the range. '
             'A well-calibrated 80% range should hold about 80% of weeks.')
    cov = coverage.copy()
    cov['Range'] = (cov['level'] * 100).astype(int).astype(str) + '% range'
    wide = cov.pivot(index='cluster_name', columns='Range', values='coverage').reindex(CLUSTER_ORDER)
    width = cov.pivot(index='cluster_name', columns='Range', values='rel_width').reindex(CLUSTER_ORDER)
    out = wide.map(lambda v: f'{v:.1%}')
    for col in width.columns:
        out[f'{col} width'] = width[col].map(lambda v: f'{v:.1f}x avg sales')
    st.dataframe(out.rename_axis('Cluster').reset_index(), hide_index=True, use_container_width=True)

    chart = alt.Chart(cov).mark_point(size=120, filled=True).encode(
        x=alt.X('level:Q', title='Target coverage', scale=alt.Scale(domain=[0.75, 1]),
                axis=alt.Axis(format='%')),
        y=alt.Y('coverage:Q', title='Actual coverage (test)', scale=alt.Scale(domain=[0.75, 1]),
                axis=alt.Axis(format='%')),
        color=alt.Color('cluster_name:N', title='Cluster', sort=CLUSTER_ORDER),
        tooltip=['cluster_name', alt.Tooltip('level:Q', format='.0%'),
                 alt.Tooltip('coverage:Q', format='.1%')])
    dom = alt.Scale(domain=[0.75, 1])
    diag = alt.Chart(pd.DataFrame({'x': [0.75, 1], 'y': [0.75, 1]})).mark_line(
        color='#999999', strokeDash=[4, 4]).encode(x=alt.X('x:Q', scale=dom), y=alt.Y('y:Q', scale=dom))
    st.altair_chart((diag + chart).properties(height=320), use_container_width=True)
    st.caption('Points above the dashed line mean the range was a little wider than needed; '
               'below it, too narrow. Ranges for slow, intermittent sellers are much wider '
               'relative to their sales, so treat their stock levels as rough.')


# ---------------- page 3: model comparison ----------------
def model_page():
    st.title('Model comparison')
    c1, c2 = st.columns(2)
    window = c1.radio('Period', ['Test (last 13 weeks)', 'Validation (4 past quarters)'],
                      horizontal=True)
    metric = c2.radio('Measure', ['MASE', 'WAPE', 'bias'], horizontal=True)
    w = 'test' if window.startswith('Test') else 'validation'
    m = metrics[metrics['window'] == w].copy()
    m['Model'] = m['config'].map(model_name)
    m['Family'] = m['config'].map(model_family)

    # the finding, computed from the file
    pure = m[m['config'] != 'per-cluster choice']
    wins = []
    for c in CLUSTER_ORDER:
        g = pure[pure['cluster_name'] == c]
        wins.append(g[g['Family'] == 'Croston / SBA']['MASE'].min()
                    < g[g['Family'] == 'Prophet']['MASE'].min())
    if all(wins):
        st.success(f'In the {w} period, the best Croston/SBA model beat the best Prophet model '
                   'on MASE in every cluster.')
    else:
        st.warning(f'In the {w} period, Croston/SBA beat Prophet in {sum(wins)} of 4 clusters.')

    sort_order = ['Per-cluster choice', 'Croston / SBA', 'Prophet', 'Naive baselines']
    chart = alt.Chart(m).mark_bar().encode(
        y=alt.Y('Model:N', sort=alt.EncodingSortField(field=metric, order='ascending'), title=None,
                axis=alt.Axis(labelLimit=260)),
        x=alt.X(f'{metric}:Q', title=metric),
        color=alt.Color('Family:N', sort=sort_order,
                        scale=alt.Scale(domain=sort_order,
                                        range=['#E45756', '#4C78A8', '#F58518', '#9D9D9D'])),
        tooltip=['Model', 'Family', alt.Tooltip(f'{metric}:Q', format='.3f'), 'items'],
    ).properties(height=260, width=320).facet(
        facet=alt.Facet('cluster_name:N', title=None, sort=CLUSTER_ORDER), columns=2
    ).resolve_scale(y='independent')
    st.altair_chart(chart)

    table = m.pivot(index='Model', columns='cluster_name', values=metric)[CLUSTER_ORDER]
    best = 'min' if metric != 'bias' else None
    styled = table.style.format('{:.3f}' if metric == 'MASE' else '{:+.1%}' if metric == 'bias'
                                else '{:.1%}')
    if best:
        styled = styled.highlight_min(axis=0, color='#d4edda')
    st.dataframe(styled, use_container_width=True, height=36 * (len(table) + 1) + 3)
    st.caption('Green marks the lowest value in each cluster. "Per-cluster choice" is the model '
               'picked on validation for each cluster, which is what the app uses; in the test '
               'quarter it is close to, but not always exactly, the best single model.'
               if w == 'test' else 'Green marks the lowest value in each cluster; these '
               'validation results decided which model each cluster uses.')


# ---------------- navigation + caveats ----------------
with st.sidebar:
    st.markdown('### CA_1 demand forecasts')
    st.caption('Trial version on sample data: one Walmart store (CA_1), 3,045 products, '
               'weekly sales Jan 2011 - May 2016 (M5 competition data).')
    with st.expander('Caveats', expanded=False):
        st.markdown(
            '- **One store only.** The method should carry over to other stores, but only CA_1 is shown.\n'
            '- **Weak cluster separation** (silhouette about 0.2-0.3). Four clusters were chosen '
            'because they are useful, not because the data splits cleanly; two of them are '
            'partly volume tiers.\n'
            '- **No inventory data.** Stock levels are forecast-based suggestions; they do not '
            'account for stock on hand, lead times or case packs.\n'
            '- **Flat forecasts.** SBA and naive give the same value for every week ahead, so '
            'holidays and promotions inside the quarter are not anticipated.\n'
            '- **Ranges are pooled by cluster**, so an individual product can be more or less '
            'predictable than its cluster suggests.')

pg = st.navigation([st.Page(product_page, title='Product forecast', default=True),
                    st.Page(cluster_page, title='Cluster overview', url_path='clusters'),
                    st.Page(model_page, title='Model comparison', url_path='models')])
pg.run()
