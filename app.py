"""Stock Planner: weekly demand forecasts and stock levels for Walmart store CA_1 (M5 data).

Trial version of the MLBA final-project app. Every forecast, range and accuracy
number comes from the team notebook (Update 5); the only calculation done here
is the stock level for the safety level the user picks.

Version 2 (UX pass for non-technical users): first-visit tour, Help & FAQ page,
"?" help on every page, plain-language labels, one answer box, colour cues that
carry meaning, a theme with the Inter font, and loading placeholders.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='CA_1 Stock Planner', page_icon=':material/inventory_2:',
                   layout='wide')

# ---------------- words and colours ----------------
CLUSTER_ORDER = ['Fast, steady sellers', 'Steady mid-volume sellers',
                 'Lumpy, seasonal sellers', 'Slow, intermittent sellers']
CLUSTER_NOTE = {
    'Fast, steady sellers': 'Sell a lot every week; almost never a week with no sales.',
    'Steady mid-volume sellers': 'Sell a moderate amount most weeks, with little seasonal swing.',
    'Lumpy, seasonal sellers': 'Sales jump around and follow a yearly pattern.',
    'Slow, intermittent sellers': 'Sell a little; about half of all weeks have no sales.',
}
CLUSTER_ICON = {
    'Fast, steady sellers': ':material/trending_up:',
    'Steady mid-volume sellers': ':material/horizontal_rule:',
    'Lumpy, seasonal sellers': ':material/show_chart:',
    'Slow, intermittent sellers': ':material/hourglass_empty:',
}
CATEGORY_NAME = {'FOODS': 'Food', 'HOUSEHOLD': 'Household', 'HOBBIES': 'Hobbies'}
WINDOW_DATES = {'test': '20 Feb - 14 May 2016', 'future': '21 May - 13 Aug 2016'}
PERIODS = {'future': 'Next 13 weeks', 'test': 'Last 13 weeks'}
SAFETY_LEVELS = [80, 85, 90, 95, 97, 99]

# One accent (blue) for the forecast and controls; other colours carry a meaning.
C_PAST, C_FC, C_ACTUAL, C_STOCK = '#6B7280', '#1F5FAD', '#D97706', '#1E7B4F'

CSS = """
<style>
.answer {background:#EEF4FB;border:1px solid #CFDFF2;border-radius:12px;padding:18px 22px;margin:4px 0 6px}
.answer .eyebrow {font-size:.78rem;font-weight:600;letter-spacing:.04em;color:#1F5FAD;text-transform:uppercase}
.answer .big {font-size:2.3rem;font-weight:700;color:#12355F;line-height:1.15;margin:4px 0 6px}
.answer .big span {font-size:1.1rem;font-weight:500;color:#3B4A5C}
.answer p {margin:0;color:#3B4A5C;font-size:.95rem;max-width:68ch}
.legend {display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.85rem;color:#3B4A5C;margin:2px 0 -4px}
.legend i {display:inline-block;width:18px;height:0;border-top:3px solid;vertical-align:middle;margin-right:6px}
.legend i.band {height:10px;border:0;border-radius:2px;background:rgba(31,95,173,.28)}
.legend i.dash {border-top-style:dashed}
.stepdots {display:flex;gap:6px;margin:2px 0 10px}
.stepdots b {width:22px;height:5px;border-radius:3px;background:#D5DEE9}
.stepdots b.on {background:#1F5FAD}
.brand {font-weight:700;font-size:1.15rem;color:#12355F;margin-bottom:0}
</style>
"""
st.html(CSS)


def model_name(config):
    if config == 'naive':
        return 'Repeat last week (naive)'
    if config == 'seasonal_naive':
        return 'Same week last year (seasonal naive)'
    if config == 'prophet_yearly':
        return 'Prophet, with yearly pattern'
    if config == 'prophet_flat':
        return 'Prophet, no yearly pattern'
    if config == 'per-cluster choice':
        return 'Method used in this app'
    kind, alpha = config.split('_a')
    return f"{'SBA' if kind == 'sba' else 'Croston'} smoothed average (alpha {alpha})"


def model_plain(config):
    """One short phrase a store manager can read."""
    if config == 'naive':
        return 'Repeats last week'
    if config.startswith('sba'):
        return 'Smoothed average'
    return model_name(config)


def model_short(config):
    """Short chart label."""
    if config == 'per-cluster choice':
        return 'Used in this app'
    if '_a' in config:
        kind, alpha = config.split('_a')
        return f"{'SBA' if kind == 'sba' else 'Croston'} (alpha {alpha})"
    return model_name(config).split(' (')[0]


def model_family(config):
    if config.startswith(('sba', 'croston')):
        return 'Smoothed averages (Croston / SBA)'
    if config.startswith('prophet'):
        return 'Prophet'
    if config == 'per-cluster choice':
        return 'Used in this app'
    return 'Simple baselines'


# ---------------- data ----------------
@st.cache_resource(show_spinner=False)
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
    items = items.set_index('item_id', drop=False)
    return fc, qt, hist, metrics, coverage, chosen, clusters, features, items


def error_quantile(qt, window, config, cluster, service):
    """Service-level quantile of past (actual - forecast) / scale for this model and cluster."""
    q = qt[(qt['window'] == window) & (qt['config'] == config) & (qt['cluster_name'] == cluster)]
    return float(np.interp(service, q['q'], q['value']))


def stock_levels(rows, qt, window, service):
    """Stock = forecast + service-level error quantile x item scale, rounded up, never below 0."""
    v = error_quantile(qt, window, rows['config'].iloc[0], rows['cluster_name'].iloc[0], service)
    return np.ceil(np.maximum(rows['forecast'] + v * rows['scale'], 0)).astype(int)


@st.cache_data(show_spinner=False)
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


def reliability(cluster):
    """Label from how wide the 95% range is relative to the group's average sales (test quarter)."""
    w = coverage[(coverage['cluster_name'] == cluster) & (coverage['level'] == 0.95)]['rel_width'].iloc[0]
    if w < 2.5:
        return 'Most reliable', 'green', ':material/verified:'
    if w < 4.5:
        return 'Fairly reliable', 'blue', ':material/check_circle:'
    return 'Rough guide', 'orange', ':material/warning:'


# Skeleton only appears if loading takes longer than a moment (it is debounced by Streamlit).
with st.skeleton(height=560):
    fc, qt, hist, metrics, coverage, chosen, clusters, features, items = load_data()


# ---------------- tour (first visit) ----------------
TOUR = [
    ('Welcome to the Stock Planner',
     'This tool suggests **how many units of a product to keep on the shelf each week** at '
     'Walmart store CA_1. It learns from 5 years of weekly sales and looks 13 weeks ahead.\n\n'
     'This tour takes about a minute. You can skip it and reopen it any time from **Help**.'),
    ('Pick a product',
     'Type a product code in the **Product** box, for example *FOODS_3_586*.\n\n'
     'Not sure which one? Open **Narrow the list** to filter by sales pattern, category '
     'or department first.'),
    ('Choose how safe you want to be',
     'The **Cover demand in** slider sets how often the shelf should have enough.\n\n'
     '**95% of weeks** means about 1 week in 20 could still run short. A higher setting '
     'means fewer empty shelves but more stock to hold.'),
    ('Read your answer',
     'The **blue box** is the number to plan with: units to keep on the shelf each week.\n\n'
     'The chart below it shows past sales (grey), the forecast (blue line), the likely '
     'range (blue shading) and the suggested stock (green dashed line).'),
    ('Check how it did before',
     'Under **Show**, pick **Last 13 weeks** to test the forecast on weeks that '
     'already happened. Orange shows what really sold, and the table flags any week the '
     'shelf would have run short.'),
    ('Help is always one click away',
     'Click **Help** (the **?** button at the top right of every page) for page tips, or '
     'open **Help & FAQ** in the menu for a short guide, a glossary of terms and answers '
     'to common questions.'),
]


def _tour_close():
    st.session_state.tour_open = False
    st.session_state.tour_step = 0
    st.session_state.tour_seen = True
    st.session_state.set_tour_cookie = True


def _tour_move(d):
    st.session_state.tour_step = max(0, min(len(TOUR) - 1, st.session_state.tour_step + d))


@st.dialog('Quick tour', width='medium', on_dismiss=_tour_close)
def tour():
    i = st.session_state.get('tour_step', 0)
    title, body = TOUR[i]
    dots = ''.join(f'<b class="{"on" if k <= i else ""}"></b>' for k in range(len(TOUR)))
    st.html(f'<div class="stepdots" aria-hidden="true">{dots}</div>')
    st.caption(f'Step {i + 1} of {len(TOUR)}')
    st.subheader(title)
    st.markdown(body)
    st.space('small')
    left, right = st.columns([1, 1], vertical_alignment='center')
    if left.button('Skip tour', type='tertiary'):
        _tour_close()
        st.rerun()
    with right.container(horizontal=True, horizontal_alignment='right'):
        if i > 0:
            st.button('Back', on_click=_tour_move, args=(-1,))
        if i < len(TOUR) - 1:
            st.button('Next', type='primary', on_click=_tour_move, args=(1,))
        elif st.button('Start planning', type='primary'):
            _tour_close()
            st.rerun()


def start_tour():
    st.session_state.tour_open = True
    st.session_state.tour_step = 0


# ---------------- shared page parts ----------------
def page_header(title, subtitle, tips):
    """Title on the left, a '?' Help popover on the right with tips for this page."""
    left, right = st.columns([5, 1], vertical_alignment='bottom')
    left.title(title)
    with right.container(horizontal=True, horizontal_alignment='right'):
        with st.popover('Help', icon=':material/help:', help='Tips for this page'):
            st.markdown('**On this page**')
            st.markdown(tips)
            if st.button('Take the 1-minute tour', icon=':material/tour:', key=f'tour_{title}',
                         width='stretch'):
                start_tour()
                st.switch_page(PAGES['plan'])
            st.page_link(PAGES['help'], label='Open Help & FAQ', icon=':material/menu_book:')
    st.markdown(f':gray[{subtitle}]')


def chart_legend(items_):
    parts = []
    for label, colour, kind in items_:
        cls = {'band': 'band', 'dash': 'dash'}.get(kind, '')
        style = '' if kind == 'band' else f'border-top-color:{colour}'
        parts.append(f'<span><i class="{cls}" style="{style}"></i>{label}</span>')
    st.html(f'<div class="legend">{"".join(parts)}</div>')


# ---------------- page 1: plan a product ----------------
def _clear_filters():
    for k in ('f_cluster', 'f_cat', 'f_dep'):
        st.session_state[k] = 'All'


def plan_page():
    page_header(
        'Plan stock for a product',
        'Pick a product and how safe you want to be. You get the units to keep on the shelf '
        'each week.',
        '- **Product**: type a code, or use *Narrow the list*.\n'
        '- **Show**: next 13 weeks, or the last 13 weeks to check accuracy.\n'
        '- **Cover demand in**: higher = fewer empty shelves, more stock.\n'
        '- The **blue box** is the number to use.')

    with st.container(border=True):
        with st.expander('Narrow the list (optional)', icon=':material/filter_list:'):
            f1, f2, f3 = st.columns(3)
            cl = f1.selectbox('Sales pattern', ['All'] + CLUSTER_ORDER, key='f_cluster',
                              help='Products are grouped by how they sell. See *Product groups*.')
            pool = items if cl == 'All' else items[items['cluster_name'] == cl]
            cat = f2.selectbox('Category', ['All'] + sorted(pool['category'].unique()), key='f_cat',
                               format_func=lambda c: CATEGORY_NAME.get(c, c))
            pool = pool if cat == 'All' else pool[pool['category'] == cat]
            dep = f3.selectbox('Department', ['All'] + sorted(pool['department'].unique()), key='f_dep')
            pool = pool if dep == 'All' else pool[pool['department'] == dep]
            st.button('Clear filters', icon=':material/close:', type='tertiary', on_click=_clear_filters)

        options = sorted(pool['item_id'])
        if not options:
            st.info('No products match these filters. Clear the filters to see all 3,045 products.',
                    icon=':material/search_off:')
            st.button('Clear filters', on_click=_clear_filters, key='clear_empty')
            return

        default = options.index('FOODS_3_586') if 'FOODS_3_586' in options else 0
        c1, c2, c3 = st.columns([1.25, 1.1, 1], gap='medium')
        item = c1.selectbox(
            f'Product ({len(options):,} to choose from)', options, index=default,
            format_func=lambda i: f"{i}  ·  {items.at[i, 'cluster_name'].split(',')[0]} seller",
            help='Type part of a code to search, for example "FOODS_3".')
        window = c2.segmented_control('Show', list(PERIODS), default='future', required=True,
                                      format_func=lambda k: PERIODS[k], width='stretch',
                                      help='Next 13 weeks: the forecast to plan with. '
                                           'Last 13 weeks: how the same method did on weeks that '
                                           'already happened.')
        pct = c3.select_slider('Cover demand in', SAFETY_LEVELS, value=95,
                               format_func=lambda v: f'{v}% of weeks',
                               help='How often the shelf should have enough. 95% means about 1 '
                                    'week in 20 could still run short.')
        service = pct / 100

    rows = fc[(fc['item_id'] == item) & (fc['window'] == window)].sort_values('h').copy()
    if rows.empty:
        st.warning(f'There is no forecast for {item} in this period. Pick another product.',
                   icon=':material/info:')
        return
    cluster, config = rows['cluster_name'].iloc[0], rows['config'].iloc[0]
    rows['stock'] = stock_levels(rows, qt, window, service)
    start = rows['week_start'].min()
    past = hist[(hist['item_id'] == item) & (hist['week_start'] < start)
                & (hist['week_start'] >= start - pd.Timedelta(weeks=52))]
    lo, hi = int(rows['stock'].min()), int(rows['stock'].max())
    stock_txt = f'{lo:,}' if lo == hi else f'{lo:,}-{hi:,}'
    weekly_fc = rows['forecast'].mean()
    rel_label, rel_colour, rel_icon = reliability(cluster)

    # ---- the answer ----
    if window == 'future':
        buffer = max(lo - weekly_fc, 0)
        wk = f'{weekly_fc:,.1f}' if weekly_fc < 10 else f'{weekly_fc:,.0f}'
        bf = f'{buffer:,.1f}' if buffer < 10 else f'{buffer:,.0f}'
        st.html(f"""<div class="answer" role="status">
          <div class="eyebrow">Your answer · {WINDOW_DATES['future']}</div>
          <div class="big">Keep about {stock_txt} units <span>on the shelf each week</span></div>
          <p>Expected sales are about <b>{wk} units a week</b>. The extra
          <b>{bf} units</b> are a safety buffer, so the shelf should cover demand in about
          <b>{pct} of every 100 weeks</b>.</p></div>""")
    else:
        covered = int((rows['actual'] <= rows['stock']).sum())
        sold, fsum = rows['actual'].sum(), rows['forecast'].sum()
        miss = (fsum - sold) / sold if sold else 0
        st.html(f"""<div class="answer" role="status">
          <div class="eyebrow">Accuracy check · {WINDOW_DATES['test']}</div>
          <div class="big">{covered} of 13 weeks covered <span>with {stock_txt} units a week</span></div>
          <p>The forecast expected <b>{fsum:,.0f} units</b> over these 13 weeks; <b>{sold:,.0f}</b>
          actually sold ({'over' if miss > 0 else 'under'} by {abs(miss):.0%}).</p></div>""")

    with st.container(horizontal=True, gap='small'):
        st.badge(cluster, icon=CLUSTER_ICON[cluster], color='gray',
                 help=CLUSTER_NOTE[cluster])
        st.badge(rel_label, icon=rel_icon, color=rel_colour,
                 help='How tight the forecast range is for this product group. See Product groups.')
        st.badge(f'Method: {model_plain(config)}', icon=':material/function:', color='gray',
                 help=model_name(config))

    k1, k2, k3 = st.columns(3)
    k1.metric('Expected sales, 13 weeks', f"{rows['forecast'].sum():,.0f} units")
    if window == 'test':
        k2.metric('Actually sold, 13 weeks', f"{rows['actual'].sum():,.0f} units")
        short = int((rows['actual'] > rows['stock']).sum())
        k3.metric('Weeks the shelf ran short', f'{short}',
                  help='Weeks where real sales were above the suggested stock.')
    else:
        k2.metric('Sold in the last 13 weeks', f"{past.tail(13)['sales'].sum():,.0f} units")
        k3.metric('Suggested stock per week', f'{stock_txt} units',
                  help='Do not add the weekly numbers together: each week is planned on its own.')

    # ---- chart ----
    st.subheader('Sales and forecast')
    legend = [('Past sales', C_PAST, 'line'), ('Forecast', C_FC, 'line'),
              ('Likely range (80% and 95%)', C_FC, 'band'), ('Suggested stock', C_STOCK, 'dash')]
    if window == 'test':
        legend.insert(2, ('What actually sold', C_ACTUAL, 'line'))
    chart_legend(legend)

    base = alt.Chart(rows).encode(x=alt.X('week_start:T', title=None,
                                          axis=alt.Axis(format='%b %Y', grid=False)))
    band95 = base.mark_area(opacity=0.14, color=C_FC).encode(
        y='lo_95:Q', y2='hi_95:Q',
        tooltip=[alt.Tooltip('week_start:T', title='Week of', format='%d %b %Y'),
                 alt.Tooltip('lo_95:Q', format=',.0f', title='Wide range, low'),
                 alt.Tooltip('hi_95:Q', format=',.0f', title='Wide range, high')])
    band80 = base.mark_area(opacity=0.22, color=C_FC).encode(y='lo_80:Q', y2='hi_80:Q')
    line_fc = base.mark_line(color=C_FC, strokeWidth=2.5).encode(
        y=alt.Y('forecast:Q', title='Units per week'),
        tooltip=[alt.Tooltip('week_start:T', title='Week of', format='%d %b %Y'),
                 alt.Tooltip('forecast:Q', format=',.1f', title='Forecast')])
    line_stock = base.mark_line(color=C_STOCK, strokeDash=[6, 4], strokeWidth=2).encode(
        y='stock:Q', tooltip=[alt.Tooltip('week_start:T', title='Week of', format='%d %b %Y'),
                              alt.Tooltip('stock:Q', title='Suggested stock')])
    line_hist = alt.Chart(past).mark_line(color=C_PAST, strokeWidth=1.6).encode(
        x='week_start:T', y='sales:Q',
        tooltip=[alt.Tooltip('week_start:T', title='Week of', format='%d %b %Y'),
                 alt.Tooltip('sales:Q', title='Sold')])
    rule = alt.Chart(pd.DataFrame({'d': [start]})).mark_rule(color='#9AA5B1', strokeDash=[2, 3]).encode(x='d:T')
    label = alt.Chart(pd.DataFrame({'d': [start], 't': ['Forecast starts']})).mark_text(
        align='left', dx=5, dy=-6, color='#52606D', fontSize=11).encode(
        x='d:T', y=alt.value(8), text='t:N')
    layers = [band95, band80, line_hist, rule, label, line_fc, line_stock]
    if window == 'test':
        layers.append(base.mark_line(color=C_ACTUAL, strokeWidth=2, point=alt.OverlayMarkDef(size=36)).encode(
            y='actual:Q', tooltip=[alt.Tooltip('week_start:T', title='Week of', format='%d %b %Y'),
                                   alt.Tooltip('actual:Q', title='Actually sold')]))
    st.altair_chart(alt.layer(*layers).properties(height=340)
                    .configure_view(strokeWidth=0).configure_axis(labelColor='#52606D',
                                                                  titleColor='#52606D'),
                    width='stretch')

    # ---- how much to trust it ----
    hit = stock_hit_rate(service).get(cluster)
    cov = coverage[coverage['cluster_name'] == cluster].set_index('level')['coverage']
    trust = (f'**How much to trust this.** {item} is a *{cluster.lower()[:-1]}* '
             f'({CLUSTER_NOTE[cluster][0].lower() + CLUSTER_NOTE[cluster][1:]}) '
             f'Last quarter, for products like this, stock set at {pct}% covered demand in '
             f'**{hit:.0%}** of weeks, and the wide range held real sales in {cov[0.95]:.0%} of weeks.')
    if rel_colour == 'orange':
        st.warning(trust + ' Sales are patchy, so treat this number as a **rough guide** and '
                   'check it against what you see in store.', icon=':material/warning:')
    else:
        st.success(trust, icon=':material/verified:')

    # ---- weekly table ----
    st.subheader('Week by week')
    table = pd.DataFrame({
        'Week of': rows['week_start'].dt.strftime('%d %b %Y'),
        'Expected sales': rows['forecast'].round(1),
        'Likely range (80%)': rows['lo_80'].round(0).astype(int).astype(str) + ' to '
                              + rows['hi_80'].round(0).astype(int).astype(str),
        'Wide range (95%)': rows['lo_95'].round(0).astype(int).astype(str) + ' to '
                            + rows['hi_95'].round(0).astype(int).astype(str),
        'Suggested stock': rows['stock'],
    })
    if window == 'test':
        table['Actually sold'] = rows['actual'].astype(int).values
        gap = (rows['actual'] - rows['stock']).astype(int).values
        table['Enough stock?'] = np.where(gap <= 0, '✓ Yes', [f'✗ Short by {g}' for g in gap])
    st.dataframe(
        table, hide_index=True, width='stretch',
        column_config={
            'Expected sales': st.column_config.NumberColumn(help='The forecast for that week.'),
            'Likely range (80%)': st.column_config.TextColumn(
                help='Real sales should land here about 8 weeks in 10.'),
            'Wide range (95%)': st.column_config.TextColumn(
                help='Real sales should land here about 19 weeks in 20.'),
            'Suggested stock': st.column_config.NumberColumn(
                help=f'Units to have on the shelf to cover demand in {pct}% of weeks.'),
        })
    st.download_button('Download weekly plan (CSV)', table.to_csv(index=False),
                       f'{item}_{window}_stock_{pct}.csv', 'text/csv', icon=':material/download:')

    with st.expander('How is the suggested stock worked out?', icon=':material/calculate:'):
        st.markdown(
            f'1. Start from the **forecast** for the week.\n'
            f'2. Look at how far real sales landed from past forecasts for products in the same '
            f'group, and take the size of miss that was only beaten {100 - pct}% of the time.\n'
            f'3. Scale that miss to this product\'s usual weekly sales, add it to the forecast, '
            f'and round up.\n\n'
            'It is a forecast-based suggestion. It does **not** know your stock on hand, '
            'delivery times or case sizes, and it does not plan for promotions or holidays.')


# ---------------- page 2: product groups ----------------
def groups_page():
    page_header(
        'Product groups',
        'Every product is in one of four groups by how it sells. Each group uses the '
        'method that worked best for it.',
        '- Each card is one group of products.\n'
        '- The **coloured label** says how reliable forecasts are for that group.\n'
        '- Open *See all the numbers* for the detailed table.')

    counts = clusters['cluster_name'].value_counts()
    test_choice = metrics[(metrics['window'] == 'test') & (metrics['config'] == 'per-cluster choice')]
    prof = features.groupby('cluster_name')[['avg_sales', 'zero_share', 'seasonality']].mean()

    cols = st.columns(2, gap='medium')
    for k, c in enumerate(CLUSTER_ORDER):
        ch = chosen[chosen['cluster_name'] == c].iloc[0]
        m = test_choice[test_choice['cluster_name'] == c].iloc[0]
        label, colour, icon = reliability(c)
        with cols[k % 2].container(border=True):
            st.markdown(f"#### {CLUSTER_ICON[c]} {c}")
            st.badge(label, icon=icon, color=colour)
            st.markdown(f':gray[{CLUSTER_NOTE[c]}]')
            a, b, d = st.columns(3)
            a.metric('Products', f'{int(counts[c]):,}')
            b.metric('Avg. weekly sales', f"{prof.loc[c, 'avg_sales']:.1f}")
            d.metric('No-sale weeks', f"{prof.loc[c, 'zero_share']:.0%}")
            st.caption(f'Method: **{model_name(ch["chosen"])}** · typical miss last quarter: '
                       f'**{m["WAPE"]:.0%}** of sales')

    with st.expander('See all the numbers', icon=':material/table:'):
        rows = []
        for c in CLUSTER_ORDER:
            m = test_choice[test_choice['cluster_name'] == c].iloc[0]
            ch = chosen[chosen['cluster_name'] == c].iloc[0]
            rows.append({'Group': c, 'Products': int(counts[c]),
                         'Avg. weekly sales': round(prof.loc[c, 'avg_sales'], 1),
                         'Weeks with no sales': f"{prof.loc[c, 'zero_share']:.0%}",
                         'Method': model_name(ch['chosen']),
                         'Error score, earlier quarters': round(ch['val_MASE'], 3),
                         'Error score, last quarter': round(m['MASE'], 3),
                         'Typical miss': f"{m['WAPE']:.0%}",
                         'Over/under': f"{m['bias']:+.0%}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch', column_config={
            'Error score, earlier quarters': st.column_config.NumberColumn(
                help='MASE on 4 earlier quarters, used to choose the method. Lower is better; '
                     'below 1 beats simply repeating last week.'),
            'Error score, last quarter': st.column_config.NumberColumn(
                help='MASE on the last 13 weeks of data, which the method had not seen.'),
            'Typical miss': st.column_config.TextColumn(
                help='WAPE: total forecast miss as a share of total sales.'),
            'Over/under': st.column_config.TextColumn(
                help='Bias: positive means the forecast was too high overall, negative too low.'),
        })

    st.subheader('Can you trust the ranges?')
    st.markdown(':gray[A range that promises 80% should hold real sales in about 80% of weeks. '
                'Dots near the dashed line kept their promise.]')
    cov = coverage.copy()
    dom = alt.Scale(domain=[0.75, 1])
    chart = alt.Chart(cov).mark_point(size=140, filled=True).encode(
        x=alt.X('level:Q', title='Range promised', scale=dom, axis=alt.Axis(format='%')),
        y=alt.Y('coverage:Q', title='Actually held', scale=dom,
                axis=alt.Axis(format='%')),
        color=alt.Color('cluster_name:N', title=None, sort=CLUSTER_ORDER,
                        legend=alt.Legend(orient='bottom', columns=2, labelLimit=0)),
        tooltip=[alt.Tooltip('cluster_name', title='Group'),
                 alt.Tooltip('level:Q', format='.0%', title='Promised'),
                 alt.Tooltip('coverage:Q', format='.1%', title='Held')])
    diag = alt.Chart(pd.DataFrame({'x': [0.75, 1], 'y': [0.75, 1]})).mark_line(
        color='#9AA5B1', strokeDash=[4, 4]).encode(x=alt.X('x:Q', scale=dom), y=alt.Y('y:Q', scale=dom))
    st.altair_chart((diag + chart).properties(height=320).configure_view(strokeWidth=0), width='stretch')
    st.caption('Above the line: the range was a little wider than needed (safe side). Below it: '
               'too narrow. Ranges for slow, intermittent sellers are very wide compared with '
               'their sales, which is why they are labelled a rough guide.')


# ---------------- page 3: forecast accuracy ----------------
SCORES = {
    'MASE': ('Error score', 'Lower is better. Below 1 means the method beat simply repeating '
                            'last week.'),
    'WAPE': ('Typical miss', 'Total forecast miss as a share of total sales. Lower is better.'),
    'bias': ('Over / under', 'Positive: forecasts were too high overall. Negative: too low. '
                             'Closer to 0 is better.'),
}


def accuracy_page():
    page_header(
        'Forecast accuracy',
        'How each forecasting method scored, so you can see why the app uses the one it does.',
        '- **Period**: last 13 weeks (a fair test) or 4 earlier quarters (used to choose).\n'
        '- **Score**: pick the measure; hover a bar for the exact value.\n'
        '- **Dark blue** bars are the method this app uses.')

    c1, c2 = st.columns(2)
    w = c1.segmented_control('Period', ['test', 'validation'], default='test', required=True,
                             format_func=lambda k: {'test': 'Last 13 weeks',
                                                    'validation': '4 earlier quarters'}[k])
    metric = c2.segmented_control('Score', list(SCORES), default='MASE', required=True,
                                  format_func=lambda k: SCORES[k][0])
    st.caption(f'**{SCORES[metric][0]}** ({metric}): {SCORES[metric][1]}')

    m = metrics[metrics['window'] == w].copy()
    m['Method'] = m['config'].map(model_name)
    m['Family'] = m['config'].map(model_family)

    pure = m[m['config'] != 'per-cluster choice']
    wins = []
    for c in CLUSTER_ORDER:
        g = pure[pure['cluster_name'] == c]
        wins.append(g[g['Family'].str.startswith('Smoothed')]['MASE'].min()
                    < g[g['Family'] == 'Prophet']['MASE'].min())
    period_txt = 'last 13 weeks' if w == 'test' else '4 earlier quarters'
    if all(wins):
        st.success(f'**Bottom line:** over the {period_txt}, the smoothed-average methods were more '
                   'accurate than Prophet in all four product groups (by error score).',
                   icon=':material/thumb_up:')
    else:
        st.warning(f'**Bottom line:** over the {period_txt}, smoothed averages beat Prophet in '
                   f'{sum(wins)} of 4 product groups.', icon=':material/info:')

    fam = ['Used in this app', 'Smoothed averages (Croston / SBA)', 'Prophet', 'Simple baselines']
    fmt = '.3f' if metric == 'MASE' else '+.1%' if metric == 'bias' else '.1%'
    m['Short'] = m['config'].map(model_short)
    chart_legend([('Used in this app', '#1F5FAD', 'line'), ('Other smoothed averages', '#9DB8DA', 'line'),
                  ('Prophet', '#D97706', 'line'), ('Simple baselines', '#C3C9D1', 'line')])
    grid = st.columns(2, gap='medium')
    for k, c in enumerate(CLUSTER_ORDER):
        g = m[m['cluster_name'] == c]
        bars = alt.Chart(g).mark_bar(cornerRadiusEnd=3, height=15).encode(
            y=alt.Y('Short:N', sort=alt.EncodingSortField(field=metric, order='ascending'), title=None,
                    axis=alt.Axis(labelLimit=190, labelOverlap=False)),
            x=alt.X(f'{metric}:Q', title=SCORES[metric][0],
                    axis=alt.Axis(format='%' if metric != 'MASE' else '', tickCount=5)),
            color=alt.Color('Family:N', legend=None,
                            scale=alt.Scale(domain=fam, range=['#1F5FAD', '#9DB8DA', '#D97706', '#C3C9D1'])),
            tooltip=[alt.Tooltip('Method'), alt.Tooltip(f'{metric}:Q', format=fmt, title=SCORES[metric][0])])
        with grid[k % 2].container(border=True):
            st.markdown(f'**{CLUSTER_ICON[c]} {c}**')
            st.altair_chart(bars.properties(height=380).configure_view(strokeWidth=0), width='stretch')

    with st.expander('See the scores as a table', icon=':material/table:'):
        table = m.pivot(index='Method', columns='cluster_name', values=metric)[CLUSTER_ORDER]
        styled = table.style.format('{:.3f}' if metric == 'MASE' else '{:+.1%}' if metric == 'bias'
                                    else '{:.1%}')
        if metric != 'bias':
            styled = styled.highlight_min(axis=0, color='#DCEFE3')
        st.dataframe(styled, width='stretch', height=36 * (len(table) + 1) + 3)
        st.caption('Green marks the best score in each group. "Method used in this app" was chosen '
                   'on the 4 earlier quarters; on the last 13 weeks it is close to, but not always '
                   'exactly, the single best method.')


# ---------------- page 4: help & FAQ ----------------
FAQ = [
    ('What does this app do?',
     'It suggests how many units of a product to keep on the shelf each week at Walmart store '
     'CA_1, based on a 13-week sales forecast and how far past forecasts missed.'),
    ('Which number should I use?',
     'The big number in the **blue box** on *Plan stock for a product*. It is the stock to have on '
     'the shelf each week.'),
    ('What does "Cover demand in 95% of weeks" mean?',
     'It is how often the shelf should have enough. At 95%, about 1 week in 20 could still run '
     'short. Move it up for fewer empty shelves (more stock), or down to hold less stock.'),
    ('Why is the suggested stock higher than expected sales?',
     'Sales go up and down. The extra units are a safety buffer for busier-than-expected weeks. '
     'The box tells you how big the buffer is.'),
    ('Can I add the weekly stock numbers together?',
     'No. Each week is planned on its own. Adding them up would overstate what you need for the '
     'quarter. Use *Expected sales, 13 weeks* for a quarter total.'),
    ('What is the difference between "Next 13 weeks" and "Last 13 weeks"?',
     '*Next 13 weeks* is the forecast to plan with (21 May - 13 Aug 2016). *Last 13 weeks* '
     'replays the forecast on weeks that already happened (20 Feb - 14 May 2016) so you can see '
     'how close it was.'),
    ('Why is the forecast a flat line?',
     'The methods that worked best here give one steady weekly number. They do not try to guess '
     'holiday or promotion spikes, so plan those separately.'),
    ('Why do some products say "Rough guide"?',
     'Slow sellers often go weeks with no sales, then sell a few. That is hard to predict, so their '
     'ranges are wide. Use the number as a starting point and check it against the shelf.'),
    ('How accurate is it?',
     'See *Forecast accuracy*. In short: the methods used here beat both simply repeating last '
     'week and the more complex Prophet model in every product group.'),
    ('Does it know what is in stock right now?',
     'No. It has no inventory, delivery-time or case-size data. It answers "how much will '
     'likely sell", not "how much to order today".'),
    ('Can I save the numbers?',
     'Yes. Use **Download weekly plan (CSV)** under the weekly table. It opens in Excel or '
     'Google Sheets.'),
    ('Where does the data come from?',
     'The public M5 competition data: weekly unit sales for 3,045 products at one Walmart store '
     '(CA_1, California), January 2011 to May 2016.'),
]
GLOSSARY = [
    ('Forecast', 'The expected sales for a week.'),
    ('Likely range (80%)', 'Where real sales should land about 8 weeks in 10.'),
    ('Wide range (95%)', 'Where real sales should land about 19 weeks in 20.'),
    ('Suggested stock', 'Forecast plus a safety buffer, rounded up.'),
    ('Cover demand in X% of weeks', 'How often the suggested stock should be enough (the "service level").'),
    ('Sales pattern / product group', 'One of four groups of products that sell in a similar way (a "cluster").'),
    ('Smoothed average (SBA)', 'A method that averages past sales and handles weeks with no sales well.'),
    ('Repeat last week (naive)', 'Uses last week\'s sales as the forecast. Used as a simple benchmark.'),
    ('Error score (MASE)', 'How big forecast misses were compared with repeating last week. Below 1 is better than that.'),
    ('Typical miss (WAPE)', 'Total forecast miss as a share of total sales.'),
    ('Over / under (bias)', 'Whether forecasts ran too high (+) or too low (-) overall.'),
]


def help_page():
    st.title('Help & FAQ')
    st.markdown(':gray[Everything you need to use the Stock Planner, in one place.]')

    with st.container(border=True):
        a, b = st.columns([3, 1], vertical_alignment='center')
        a.markdown('**New here?** Take the 1-minute tour. It shows where to click and how to read '
                   'the answer.')
        if b.button('Take the tour', icon=':material/tour:', type='primary', width='stretch'):
            start_tour()
            st.switch_page(PAGES['plan'])

    st.subheader('Quick start')
    st.markdown(
        '1. Open **Plan stock for a product** and pick a product.\n'
        '2. Set **Cover demand in**. 95% of weeks is a sensible default.\n'
        '3. Read the **blue box**: units to keep on the shelf each week.\n'
        '4. Optional: switch **Show** to *Last 13 weeks* to see how the forecast did before.\n'
        '5. Optional: **Download weekly plan (CSV)** to keep the numbers.')

    st.subheader('Reading the chart')
    chart_legend([('Past sales', C_PAST, 'line'), ('Forecast', C_FC, 'line'),
                  ('What actually sold (accuracy check only)', C_ACTUAL, 'line'),
                  ('Likely range', C_FC, 'band'), ('Suggested stock', C_STOCK, 'dash')])
    st.markdown(':gray[Colour labels: **green** = most reliable, **blue** = fairly reliable, '
                '**orange** = rough guide. Each label also has an icon and words, so colour is '
                'never the only cue.]')

    st.subheader('Common questions')
    for q, a in FAQ:
        with st.expander(q):
            st.markdown(a)

    st.subheader('Words used in this app')
    st.markdown('| Term | What it means |\n|---|---|\n'
                + '\n'.join(f'| **{t}** | {d} |' for t, d in GLOSSARY))

    st.subheader('Limits of this trial')
    st.markdown(
        '- **One store only.** The method should carry over to other stores, but only CA_1 is shown.\n'
        '- **Groups overlap.** The four groups are useful but not sharply separated '
        '(silhouette about 0.2-0.3); two are partly volume tiers.\n'
        '- **No inventory data.** Suggestions ignore stock on hand, delivery times and case packs.\n'
        '- **Flat forecasts.** Holidays and promotions inside the 13 weeks are not anticipated.\n'
        '- **Ranges are set per group**, so a single product can be more or less predictable '
        'than its group.')


# ---------------- navigation ----------------
PAGES = {
    'plan': st.Page(plan_page, title='Plan stock for a product', icon=':material/inventory_2:',
                    default=True),
    'groups': st.Page(groups_page, title='Product groups', icon=':material/category:',
                      url_path='clusters'),
    'accuracy': st.Page(accuracy_page, title='Forecast accuracy', icon=':material/analytics:',
                        url_path='models'),
    'help': st.Page(help_page, title='Help & FAQ', icon=':material/help:', url_path='help'),
}

with st.sidebar:
    st.html('<p class="brand">CA_1 Stock Planner</p>')
    st.caption('Walmart store CA_1 · 3,045 products · weekly sales 2011-2016')
    st.badge('Trial version · sample data', icon=':material/science:', color='blue')
    st.space('small')
    if st.button('Take the tour', icon=':material/tour:', width='stretch', key='sb_tour'):
        start_tour()
        st.switch_page(PAGES['plan'])

pg = st.navigation({'Planner': [PAGES['plan'], PAGES['groups'], PAGES['accuracy']],
                    'Support': [PAGES['help']]})

# First visit: open the tour once (remembered in this browser with a cookie).
if 'tour_seen' not in st.session_state:
    st.session_state.tour_seen = st.context.cookies.get('ca1_tour') == 'done'
    if not st.session_state.tour_seen and pg.url_path in ('', None):
        start_tour()

pg.run()

if st.session_state.get('tour_open'):
    tour()
if st.session_state.pop('set_tour_cookie', False):
    st.html("<script>document.cookie='ca1_tour=done; max-age=31536000; path=/; SameSite=Lax'</script>",
            unsafe_allow_javascript=True)
