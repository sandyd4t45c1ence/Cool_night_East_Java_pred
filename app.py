import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as stimport json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title='Dashboard Cool Night Jawa Timur', page_icon='🌙', layout='wide')

DATA = Path(__file__).parent / 'dashboard_data'
PROV = 'Jawa Timur'
KOORD = ['latitude', 'longitude']
TARGET = 'tmin_night'

# Palet malam (Cool Night)
C_TEXT = '#0f172a'
C_MUTED = '#64748b'
C_AKT = '#0369a1'
C_THR = '#64748b'
C_COOL = '#dc2626'
FONT_STACK = '"Mona Sans", "Helvetica Neue", Helvetica, Arial, sans-serif'

MODEL_KOL = {
    'Linear Regression lag-1': 'pred_lr',
    'SARIMAX (harmonik + ARMA)': 'pred_sarimax',
}
MODEL_WARNA = {
    'Linear Regression lag-1': '#b45309',
    'SARIMAX (harmonik + ARMA)': '#0f766e',
}
MENU = ['Aktual vs prediksi', 'Tren per wilayah', 'Peta frekuensi']


def terapkan_tema():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Mona+Sans:wght@400;600;700&display=swap');

        .stApp {{
            background: #f6f5f2;
            color: {C_TEXT};
            font-family: {FONT_STACK};
        }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #0f172a;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }}
        section[data-testid="stSidebar"] * {{
            color: #e2e8f0 !important;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            width: 100%;
            justify-content: flex-start;
            text-align: left;
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 10px;
            padding: 10px 14px;
            color: #e2e8f0 !important;
            box-shadow: none;
            transition: background 0.15s ease, border-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] .stButton > button:hover {{
            background: rgba(255, 255, 255, 0.10);
            border-color: rgba(255, 255, 255, 0.24);
            color: #ffffff !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: rgba(56, 189, 248, 0.18);
            border-color: rgba(56, 189, 248, 0.60);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14);
            font-weight: 600;
        }}
        label[data-testid="stWidgetLabel"] p {{
            color: #475569 !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background-color: rgba(15, 23, 42, 0.08) !important;
            border-color: rgba(15, 23, 42, 0.18) !important;
            color: #0f172a !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="input"] input {{
            color: #0f172a !important;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }}
        .app-header {{
            padding: 6px 0 16px;
            margin-bottom: 18px;
            border-bottom: 1px solid rgba(15, 23, 42, 0.12);
        }}
        .app-header h1 {{
            font-family: {FONT_STACK};
            font-size: 24px;
            line-height: 29px;
            font-weight: 600;
            color: {C_TEXT};
            margin: 0 0 6px 0;
        }}
        .app-header p {{
            font-size: 14px;
            color: #475569;
            margin: 0;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr 1.45fr;
            gap: 14px;
            margin: 10px 0 16px 0;
        }}
        @media (max-width: 900px) {{
            .kpi-grid {{ grid-template-columns: 1fr; }}
        }}
        .kpi-card {{
            background: rgba(15, 23, 42, 0.04);
            border: 1px solid rgba(15, 23, 42, 0.10);
            border-radius: 12px;
            padding: 16px 20px;
        }}
        .kpi-label {{
            font-size: 12px;
            font-weight: 600;
            color: #475569;
            margin-bottom: 6px;
        }}
        .kpi-value {{
            font-size: 26px;
            font-weight: 700;
            line-height: 1.15;
            color: #0f172a;
            margin-bottom: 6px;
        }}
        .kpi-sub {{
            font-size: 12px;
            color: {C_MUTED};
        }}
        .kpi-sub.cool {{
            color: {C_COOL};
            font-weight: 600;
        }}
        .model-row {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            padding: 6px 0;
            border-bottom: 1px solid rgba(15, 23, 42, 0.10);
            font-size: 13px;
        }}
        .model-row:last-child {{
            border-bottom: none;
            padding-bottom: 0;
        }}
        .model-name {{
            color: #1e293b;
            font-weight: 600;
        }}
        .model-val {{
            color: #0f172a;
            font-variant-numeric: tabular-nums;
        }}
        .model-diff {{
            color: {C_MUTED};
            font-size: 12px;
            margin-left: 6px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Util
# ============================================================
def siapkan_diwakili(df):
    if 'diwakili' not in df.columns:
        df['diwakili'] = False
    df['diwakili'] = df['diwakili'].fillna(False).astype(bool)
    return df


def buat_label(df):
    lab = df['NAME_2'] + ' (' + df['TYPE_2'].fillna('-') + ')'
    return lab.where(~df['diwakili'], lab + ' *')


def tata(fig, tinggi=400, margin_atas=55):
    fig.update_layout(
        height=tinggi,
        margin=dict(l=12, r=12, t=margin_atas, b=12),
        template='plotly_white',
        paper_bgcolor='rgba(0, 0, 0, 0)',
        plot_bgcolor='rgba(255, 255, 255, 0.7)',
        font=dict(family=FONT_STACK, color='#1e293b'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0, font=dict(color='#1e293b')),
        xaxis=dict(gridcolor='rgba(15, 23, 42, 0.07)', tickfont=dict(color='#475569'), title_font=dict(color='#475569')),
        yaxis=dict(gridcolor='rgba(15, 23, 42, 0.07)', tickfont=dict(color='#475569'), title_font=dict(color='#475569')),
    )
    return fig


# ============================================================
# Pemuatan data (di-cache)
# ============================================================
@st.cache_data(show_spinner=False)
def muat_wilayah():
    wil = siapkan_diwakili(pd.read_csv(DATA / 'titik_wilayah.csv'))
    wil[KOORD] = wil[KOORD].astype(float).round(3)
    wil = wil[wil['NAME_1'] == PROV].copy()
    wil['label'] = buat_label(wil)
    return wil


@st.cache_data(show_spinner=False)
def muat_tren():
    t = siapkan_diwakili(pd.read_parquet(DATA / 'tren_wilayah.parquet'))
    t = t[t['NAME_1'] == PROV].copy()
    t['night_date'] = pd.to_datetime(t['night_date'])
    t['label'] = buat_label(t)
    return t


@st.cache_data(show_spinner=False)
def muat_frekuensi():
    return pd.read_csv(DATA / 'frekuensi.csv')


@st.cache_data(show_spinner=False)
def garis_batas():
    with open(DATA / 'jawa.geojson', encoding='utf-8') as f:
        gj = json.load(f)
    xs, ys = [], []
    for feat in gj['features']:
        if feat.get('properties', {}).get('NAME_1', PROV) != PROV:
            continue
        g = feat['geometry']
        polys = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
        for poly in polys:
            for ring in poly:
                xs += [c[0] for c in ring] + [None]
                ys += [c[1] for c in ring] + [None]
    return xs, ys


@st.cache_resource(show_spinner=False)
def muat_eval():
    pe = siapkan_diwakili(pd.read_parquet(DATA / 'prediksi_eval.parquet'))
    pe['night_date'] = pd.to_datetime(pe['night_date'])
    pe['label'] = buat_label(pe)
    return pe


def info_wilayah(wil, lab):
    r = wil[wil['label'] == lab].iloc[0]
    if r['diwakili']:
        teks = (
            'Wilayah ini tidak memiliki titik ERA5 di dalamnya, jadi datanya memakai titik ERA5 '
            'terdekat dari pusat wilayah'
        )
        jar = r.get('jarak_km', np.nan)
        if pd.notna(jar):
            teks += f' (sekitar {jar:.0f} km)'
        st.info(teks + '. Angkanya bukan pengukuran khusus wilayah ini dan bisa sama dengan wilayah di sekitarnya.')


def ringkas_eval(d, kol):
    """Rata-rata harian per wilayah dari prediksi_eval."""
    agg = {'tmin': (TARGET, 'mean'), 'thr': ('thr_p10', 'mean'), 'n': (TARGET, 'size')}
    for c in kol.values():
        agg[c] = (c, 'mean')
    return d.groupby('night_date').agg(**agg)


# ============================================================
# Halaman 1: Aktual vs prediksi
# ============================================================
def halaman_aktual(wil, wilayah, awal):
    pe = muat_eval()
    kol = {m: c for m, c in MODEL_KOL.items() if c in pe.columns}

    c1, c2 = st.columns([2, 1])
    lab = c1.selectbox('Kabupaten/Kota', wilayah, index=awal, key='w1')
    d = pe[pe['label'] == lab]
    if d.empty:
        st.warning(f'Data evaluasi untuk {lab} tidak tersedia. Pilih kabupaten/kota lain pada daftar di atas.')
        return

    g = ringkas_eval(d, kol)
    tmin_d, tmax_d = g.index.min().date(), g.index.max().date()
    tgl = c2.date_input('Tanggal', value=tmax_d, min_value=tmin_d, max_value=tmax_d, key='t1')
    info_wilayah(wil, lab)

    t = pd.Timestamp(tgl)
    if t not in g.index:
        st.warning(f'Tanggal {t.date()} tidak tersedia di data. Pilih tanggal antara {tmin_d} dan {tmax_d}.')
        return

    r, n = g.loc[t], int(g.loc[t, 'n'])
    selisih_p10 = r['tmin'] - r['thr']
    is_cool = selisih_p10 < 0
    status_cls = 'cool' if is_cool else ''
    status_txt = (
        f'Cool night ({selisih_p10:+.2f} °C di bawah ambang)'
        if is_cool
        else f'{selisih_p10:+.2f} °C di atas ambang P10'
    )

    baris_model = ''.join(
        f'<div class="model-row">'
        f'<span class="model-name">{m}</span>'
        f'<span class="model-val">{r[c]:.2f} °C'
        f'<span class="model-diff">({r[c] - r["tmin"]:+.2f} °C)</span></span>'
        f'</div>'
        for m, c in kol.items()
    )

    st.markdown(
        f'<div class="kpi-grid">'
        f'  <div class="kpi-card">'
        f'    <div class="kpi-label">Tmin aktual (ERA5) · {t.date()}</div>'
        f'    <div class="kpi-value">{r["tmin"]:.2f} °C</div>'
        f'    <div class="kpi-sub {status_cls}">{status_txt}</div>'
        f'  </div>'
        f'  <div class="kpi-card">'
        f'    <div class="kpi-label">Ambang P10 lokal</div>'
        f'    <div class="kpi-value">{r["thr"]:.2f} °C</div>'
        f'    <div class="kpi-sub">{n} titik ERA5 · data latih (≤2022)</div>'
        f'  </div>'
        f'  <div class="kpi-card">'
        f'    <div class="kpi-label">Prediksi model & selisih thd aktual</div>'
        f'    {baris_model}'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    w = g.loc[t - pd.Timedelta(days=45): t + pd.Timedelta(days=45)]
    bawah = w[w['tmin'] < w['thr']]
    kolom_y = ['tmin', 'thr'] + list(kol.values())
    ymin, ymax = float(w[kolom_y].min().min()), float(w[kolom_y].max().max())

    fig = go.Figure()
    fig.add_scatter(x=w.index, y=w['tmin'], name='Aktual', line=dict(color=C_AKT, width=2.4))
    for m, c in kol.items():
        fig.add_scatter(x=w.index, y=w[c], name=m, line=dict(color=MODEL_WARNA.get(m, C_TEXT), width=1.6))
    fig.add_scatter(x=w.index, y=w['thr'], name='Ambang P10', line=dict(color=C_THR, width=1.5, dash='dash'))
    fig.add_scatter(
        x=bawah.index, y=bawah['tmin'], name='Di bawah ambang', mode='markers',
        marker=dict(color=C_COOL, size=7),
    )
    fig.add_scatter(
        x=[t, t], y=[ymin, ymax], mode='lines', name='Tanggal dipilih',
        line=dict(color=C_COOL, width=1, dash='dot'),
    )
    fig.update_layout(yaxis_title='Tmin malam (°C)')
    st.plotly_chart(tata(fig, tinggi=390, margin_atas=55), theme=None, width='stretch')
    st.caption(
        'Prediksi untuk 2023-2026 dibuat dari data sampai 2022 dan dibandingkan dengan data ERA5 yang tercatat. '
        'Ambang P10 dihitung dari data latih (≤2022).'
    )


# ============================================================
# Halaman 2: Tren per wilayah
# ============================================================
def halaman_tren(tren, wilayah, awal):
    lab = st.selectbox('Kabupaten/Kota', wilayah, index=awal, key='w2')
    wil = muat_wilayah()
    info_wilayah(wil, lab)

    s = tren[tren['label'] == lab].sort_values('night_date').set_index('night_date')[TARGET]
    if s.empty:
        st.warning(f'Data tren untuk {lab} tidak tersedia. Pilih kabupaten/kota lain pada daftar di atas.')
        return

    st.subheader(f'Tren Tmin malam · {lab}')
    st.caption('Perbandingan suhu minimum malam harian terhadap rata-rata bergerak 30 hari dan 365 hari (1995-2026).')

    fig = go.Figure()
    fig.add_scatter(x=s.index, y=s.values, name='Harian', line=dict(color=C_AKT, width=0.6), opacity=0.35)
    fig.add_scatter(
        x=s.index, y=s.rolling(30, min_periods=10).mean(), name='Rata-rata 30 hari',
        line=dict(color='#b45309', width=1.6),
    )
    fig.add_scatter(
        x=s.index, y=s.rolling(365, min_periods=180).mean(), name='Rata-rata 365 hari',
        line=dict(color='#0f172a', width=2.4),
    )
    fig.update_layout(yaxis_title='Tmin malam (°C)')
    st.plotly_chart(tata(fig, tinggi=460, margin_atas=60), theme=None, width='stretch')


# ============================================================
# Halaman 3: Peta frekuensi
# ============================================================
def halaman_peta():
    frek = muat_frekuensi()
    xs, ys = garis_batas()
    lo, hi = frek['frek_cool_night'].min(), frek['frek_cool_night'].max()
    # Skala simetris di sekitar 10% (nilai harapan), supaya warna menunjukkan selisih terhadap 10%
    dev = max(abs(lo - 10), abs(hi - 10), 0.01)

    st.subheader(f'Frekuensi cool night per titik, 1995-2026 (rentang {lo:.2f}-{hi:.2f}%)')

    fig = go.Figure()
    fig.add_scatter(
        x=xs, y=ys, mode='lines', line=dict(color='#64748b', width=0.8),
        hoverinfo='skip', showlegend=False,
    )
    fig.add_scatter(
        x=frek['longitude'], y=frek['latitude'], mode='markers', showlegend=False,
        marker=dict(
            symbol='square', size=14, color=frek['frek_cool_night'],
            colorscale=[[0, '#0369a1'], [0.5, '#64748b'], [1, '#b45309']],
            cmin=10 - dev, cmax=10 + dev, cmid=10,
            colorbar=dict(title='% malam cool night', tickvals=[10 - dev, 10, 10 + dev],
                          ticktext=[f'{10 - dev:.2f}', '10 (harapan)', f'{10 + dev:.2f}']),
        ),
        customdata=frek['frek_cool_night'],
        hovertemplate='Lon %{x:.2f}, Lat %{y:.2f}<br>Cool night: %{customdata:.2f}%<extra></extra>',
    )
    fig.update_layout(
        xaxis_title='Bujur (°BT)',
        yaxis_title='Lintang (°)',
        yaxis=dict(scaleanchor='x', scaleratio=1),
    )
    st.plotly_chart(tata(fig, tinggi=500, margin_atas=20), theme=None, width='stretch')
    st.caption(
        'Frekuensi mendekati 10% di semua titik karena ambang dihitung per titik dan per hari kalender '
        'dengan persentil ke-10. Peta ini memeriksa konsistensi definisi, bukan membandingkan wilayah '
        'mana yang lebih dingin. Biru = di bawah 10%, abu-abu = 10%, kuning = di atas 10%.'
    )


# ============================================================
# Main
# ============================================================
def main():
    terapkan_tema()

    st.markdown(
        '<div class="app-header">'
        '<h1>Dashboard Cool Night Jawa Timur</h1>'
        '<p>Cool night: Tmin malam di bawah P10 lokal (per titik grid, jendela 5 hari). '
        'Data ERA5 malam 18.00-06.00 WIB, 1995-2026.</p></div>',
        unsafe_allow_html=True,
    )

    if 'halaman' not in st.session_state:
        st.session_state['halaman'] = MENU[0]
    st.sidebar.markdown('**Menu**')
    for item in MENU:
        st.sidebar.button(
            item, key=f'nav_{item}', width='stretch',
            type='primary' if st.session_state['halaman'] == item else 'secondary',
            on_click=lambda x=item: st.session_state.update(halaman=x),
        )
    halaman = st.session_state['halaman']

    wil = muat_wilayah()
    wilayah = sorted(wil['label'].unique())
    awal = next((i for i, x in enumerate(wilayah) if 'Surabaya' in x), 0)

    if halaman == MENU[0]:
        halaman_aktual(wil, wilayah, awal)
    elif halaman == MENU[1]:
        halaman_tren(muat_tren(), wilayah, awal)
    else:
        halaman_peta()


main()

st.set_page_config(page_title='Dashboard Cool Night Jawa Timur', page_icon='🌙', layout='wide')

DATA = Path(__file__).parent / 'dashboard_data'
PROV = 'Jawa Timur'
KOORD = ['latitude', 'longitude']
TARGET = 'tmin_night'

# Palet malam (Cool Night)
C_TEXT = '#0f172a'
C_MUTED = '#64748b'
C_AKT = '#0369a1'
C_THR = '#64748b'
C_COOL = '#dc2626'
FONT_STACK = '"Mona Sans", "Helvetica Neue", Helvetica, Arial, sans-serif'

MODEL_KOL = {
    'Linear Regression lag-1': 'pred_lr',
    'SARIMAX (harmonik + ARMA)': 'pred_sarimax',
}
MODEL_WARNA = {
    'Linear Regression lag-1': '#b45309',
    'SARIMAX (harmonik + ARMA)': '#0f766e',
}
MENU = ['Aktual vs prediksi', 'Tren per wilayah', 'Peta frekuensi']


def terapkan_tema():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Mona+Sans:wght@400;600;700&display=swap');

        .stApp {{
            background: #f6f5f2;
            color: {C_TEXT};
            font-family: {FONT_STACK};
        }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #ece9e2;
            border-right: 1px solid rgba(15, 23, 42, 0.08);
        }}
        section[data-testid="stSidebar"] * {{
            color: #1e293b !important;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            width: 100%;
            justify-content: flex-start;
            text-align: left;
            background: rgba(15, 23, 42, 0.05);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(15, 23, 42, 0.12);
            border-radius: 10px;
            padding: 10px 14px;
            color: #1e293b !important;
            box-shadow: none;
            transition: background 0.15s ease, border-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] .stButton > button:hover {{
            background: rgba(15, 23, 42, 0.10);
            border-color: rgba(15, 23, 42, 0.24);
            color: #0f172a !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: rgba(3, 105, 161, 0.18);
            border-color: rgba(3, 105, 161, 0.60);
            box-shadow: inset 0 1px 0 rgba(15, 23, 42, 0.14);
            font-weight: 600;
        }}
        label[data-testid="stWidgetLabel"] p {{
            color: #475569 !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background-color: rgba(15, 23, 42, 0.08) !important;
            border-color: rgba(15, 23, 42, 0.18) !important;
            color: #0f172a !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="input"] input {{
            color: #0f172a !important;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }}
        .app-header {{
            padding: 6px 0 16px;
            margin-bottom: 18px;
            border-bottom: 1px solid rgba(15, 23, 42, 0.12);
        }}
        .app-header h1 {{
            font-family: {FONT_STACK};
            font-size: 24px;
            line-height: 29px;
            font-weight: 600;
            color: {C_TEXT};
            margin: 0 0 6px 0;
        }}
        .app-header p {{
            font-size: 14px;
            color: #475569;
            margin: 0;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr 1.45fr;
            gap: 14px;
            margin: 10px 0 16px 0;
        }}
        @media (max-width: 900px) {{
            .kpi-grid {{ grid-template-columns: 1fr; }}
        }}
        .kpi-card {{
            background: rgba(15, 23, 42, 0.04);
            border: 1px solid rgba(15, 23, 42, 0.10);
            border-radius: 12px;
            padding: 16px 20px;
        }}
        .kpi-label {{
            font-size: 12px;
            font-weight: 600;
            color: #475569;
            margin-bottom: 6px;
        }}
        .kpi-value {{
            font-size: 26px;
            font-weight: 700;
            line-height: 1.15;
            color: #0f172a;
            margin-bottom: 6px;
        }}
        .kpi-sub {{
            font-size: 12px;
            color: {C_MUTED};
        }}
        .kpi-sub.cool {{
            color: {C_COOL};
            font-weight: 600;
        }}
        .model-row {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            padding: 6px 0;
            border-bottom: 1px solid rgba(15, 23, 42, 0.10);
            font-size: 13px;
        }}
        .model-row:last-child {{
            border-bottom: none;
            padding-bottom: 0;
        }}
        .model-name {{
            color: #1e293b;
            font-weight: 600;
        }}
        .model-val {{
            color: #0f172a;
            font-variant-numeric: tabular-nums;
        }}
        .model-diff {{
            color: {C_MUTED};
            font-size: 12px;
            margin-left: 6px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Util
# ============================================================
def siapkan_diwakili(df):
    if 'diwakili' not in df.columns:
        df['diwakili'] = False
    df['diwakili'] = df['diwakili'].fillna(False).astype(bool)
    return df


def buat_label(df):
    lab = df['NAME_2'] + ' (' + df['TYPE_2'].fillna('-') + ')'
    return lab.where(~df['diwakili'], lab + ' *')


def tata(fig, tinggi=400, margin_atas=55):
    fig.update_layout(
        height=tinggi,
        margin=dict(l=12, r=12, t=margin_atas, b=12),
        template='plotly_white',
        paper_bgcolor='rgba(0, 0, 0, 0)',
        plot_bgcolor='rgba(15, 23, 42, 0.6)',
        font=dict(family=FONT_STACK, color='#1e293b'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0, font=dict(color='#1e293b')),
        xaxis=dict(gridcolor='rgba(15, 23, 42, 0.07)', tickfont=dict(color='#475569'), title_font=dict(color='#475569')),
        yaxis=dict(gridcolor='rgba(15, 23, 42, 0.07)', tickfont=dict(color='#475569'), title_font=dict(color='#475569')),
    )
    return fig


# ============================================================
# Pemuatan data (di-cache)
# ============================================================
@st.cache_data(show_spinner=False)
def muat_wilayah():
    wil = siapkan_diwakili(pd.read_csv(DATA / 'titik_wilayah.csv'))
    wil[KOORD] = wil[KOORD].astype(float).round(3)
    wil = wil[wil['NAME_1'] == PROV].copy()
    wil['label'] = buat_label(wil)
    return wil


@st.cache_data(show_spinner=False)
def muat_tren():
    t = siapkan_diwakili(pd.read_parquet(DATA / 'tren_wilayah.parquet'))
    t = t[t['NAME_1'] == PROV].copy()
    t['night_date'] = pd.to_datetime(t['night_date'])
    t['label'] = buat_label(t)
    return t


@st.cache_data(show_spinner=False)
def muat_frekuensi():
    return pd.read_csv(DATA / 'frekuensi.csv')


@st.cache_data(show_spinner=False)
def garis_batas():
    with open(DATA / 'jawa.geojson', encoding='utf-8') as f:
        gj = json.load(f)
    xs, ys = [], []
    for feat in gj['features']:
        if feat.get('properties', {}).get('NAME_1', PROV) != PROV:
            continue
        g = feat['geometry']
        polys = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
        for poly in polys:
            for ring in poly:
                xs += [c[0] for c in ring] + [None]
                ys += [c[1] for c in ring] + [None]
    return xs, ys


@st.cache_resource(show_spinner=False)
def muat_eval():
    pe = siapkan_diwakili(pd.read_parquet(DATA / 'prediksi_eval.parquet'))
    pe['night_date'] = pd.to_datetime(pe['night_date'])
    pe['label'] = buat_label(pe)
    return pe


def info_wilayah(wil, lab):
    r = wil[wil['label'] == lab].iloc[0]
    if r['diwakili']:
        teks = (
            'Wilayah ini tidak memiliki titik ERA5 di dalamnya, jadi datanya memakai titik ERA5 '
            'terdekat dari pusat wilayah'
        )
        jar = r.get('jarak_km', np.nan)
        if pd.notna(jar):
            teks += f' (sekitar {jar:.0f} km)'
        st.info(teks + '. Angkanya bukan pengukuran khusus wilayah ini dan bisa sama dengan wilayah di sekitarnya.')


def ringkas_eval(d, kol):
    """Rata-rata harian per wilayah dari prediksi_eval."""
    agg = {'tmin': (TARGET, 'mean'), 'thr': ('thr_p10', 'mean'), 'n': (TARGET, 'size')}
    for c in kol.values():
        agg[c] = (c, 'mean')
    return d.groupby('night_date').agg(**agg)


# ============================================================
# Halaman 1: Aktual vs prediksi
# ============================================================
def halaman_aktual(wil, wilayah, awal):
    pe = muat_eval()
    kol = {m: c for m, c in MODEL_KOL.items() if c in pe.columns}

    c1, c2 = st.columns([2, 1])
    lab = c1.selectbox('Kabupaten/Kota', wilayah, index=awal, key='w1')
    d = pe[pe['label'] == lab]
    if d.empty:
        st.warning(f'Data evaluasi untuk {lab} tidak tersedia. Pilih kabupaten/kota lain pada daftar di atas.')
        return

    g = ringkas_eval(d, kol)
    tmin_d, tmax_d = g.index.min().date(), g.index.max().date()
    tgl = c2.date_input('Tanggal', value=tmax_d, min_value=tmin_d, max_value=tmax_d, key='t1')
    info_wilayah(wil, lab)

    t = pd.Timestamp(tgl)
    if t not in g.index:
        st.warning(f'Tanggal {t.date()} tidak tersedia di data. Pilih tanggal antara {tmin_d} dan {tmax_d}.')
        return

    r, n = g.loc[t], int(g.loc[t, 'n'])
    selisih_p10 = r['tmin'] - r['thr']
    is_cool = selisih_p10 < 0
    status_cls = 'cool' if is_cool else ''
    status_txt = (
        f'Cool night ({selisih_p10:+.2f} °C di bawah ambang)'
        if is_cool
        else f'{selisih_p10:+.2f} °C di atas ambang P10'
    )

    baris_model = ''.join(
        f'<div class="model-row">'
        f'<span class="model-name">{m}</span>'
        f'<span class="model-val">{r[c]:.2f} °C'
        f'<span class="model-diff">({r[c] - r["tmin"]:+.2f} °C)</span></span>'
        f'</div>'
        for m, c in kol.items()
    )

    st.markdown(
        f'<div class="kpi-grid">'
        f'  <div class="kpi-card">'
        f'    <div class="kpi-label">Tmin aktual (ERA5) · {t.date()}</div>'
        f'    <div class="kpi-value">{r["tmin"]:.2f} °C</div>'
        f'    <div class="kpi-sub {status_cls}">{status_txt}</div>'
        f'  </div>'
        f'  <div class="kpi-card">'
        f'    <div class="kpi-label">Ambang P10 lokal</div>'
        f'    <div class="kpi-value">{r["thr"]:.2f} °C</div>'
        f'    <div class="kpi-sub">{n} titik ERA5 · data latih (≤2022)</div>'
        f'  </div>'
        f'  <div class="kpi-card">'
        f'    <div class="kpi-label">Prediksi model & selisih thd aktual</div>'
        f'    {baris_model}'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    w = g.loc[t - pd.Timedelta(days=45): t + pd.Timedelta(days=45)]
    bawah = w[w['tmin'] < w['thr']]
    kolom_y = ['tmin', 'thr'] + list(kol.values())
    ymin, ymax = float(w[kolom_y].min().min()), float(w[kolom_y].max().max())

    fig = go.Figure()
    fig.add_scatter(x=w.index, y=w['tmin'], name='Aktual', line=dict(color=C_AKT, width=2.4))
    for m, c in kol.items():
        fig.add_scatter(x=w.index, y=w[c], name=m, line=dict(color=MODEL_WARNA.get(m, C_TEXT), width=1.6))
    fig.add_scatter(x=w.index, y=w['thr'], name='Ambang P10', line=dict(color=C_THR, width=1.5, dash='dash'))
    fig.add_scatter(
        x=bawah.index, y=bawah['tmin'], name='Di bawah ambang', mode='markers',
        marker=dict(color=C_COOL, size=7),
    )
    fig.add_scatter(
        x=[t, t], y=[ymin, ymax], mode='lines', name='Tanggal dipilih',
        line=dict(color=C_COOL, width=1, dash='dot'),
    )
    fig.update_layout(yaxis_title='Tmin malam (°C)')
    st.plotly_chart(tata(fig, tinggi=390, margin_atas=55), theme=None, width='stretch')
    st.caption(
        'Prediksi untuk 2023-2026 dibuat dari data sampai 2022 dan dibandingkan dengan data ERA5 yang tercatat. '
        'Ambang P10 dihitung dari data latih (≤2022).'
    )


# ============================================================
# Halaman 2: Tren per wilayah
# ============================================================
def halaman_tren(tren, wilayah, awal):
    lab = st.selectbox('Kabupaten/Kota', wilayah, index=awal, key='w2')
    wil = muat_wilayah()
    info_wilayah(wil, lab)

    s = tren[tren['label'] == lab].sort_values('night_date').set_index('night_date')[TARGET]
    if s.empty:
        st.warning(f'Data tren untuk {lab} tidak tersedia. Pilih kabupaten/kota lain pada daftar di atas.')
        return

    st.subheader(f'Tren Tmin malam · {lab}')
    st.caption('Perbandingan suhu minimum malam harian terhadap rata-rata bergerak 30 hari dan 365 hari (1995-2026).')

    fig = go.Figure()
    fig.add_scatter(x=s.index, y=s.values, name='Harian', line=dict(color=C_AKT, width=0.6), opacity=0.35)
    fig.add_scatter(
        x=s.index, y=s.rolling(30, min_periods=10).mean(), name='Rata-rata 30 hari',
        line=dict(color='#b45309', width=1.6),
    )
    fig.add_scatter(
        x=s.index, y=s.rolling(365, min_periods=180).mean(), name='Rata-rata 365 hari',
        line=dict(color='#0f172a', width=2.4),
    )
    fig.update_layout(yaxis_title='Tmin malam (°C)')
    st.plotly_chart(tata(fig, tinggi=460, margin_atas=60), theme=None, width='stretch')


# ============================================================
# Halaman 3: Peta frekuensi
# ============================================================
def halaman_peta():
    frek = muat_frekuensi()
    xs, ys = garis_batas()
    lo, hi = frek['frek_cool_night'].min(), frek['frek_cool_night'].max()
    # Skala simetris di sekitar 10% (nilai harapan), supaya warna menunjukkan selisih terhadap 10%
    dev = max(abs(lo - 10), abs(hi - 10), 0.01)

    st.subheader(f'Frekuensi cool night per titik, 1995-2026 (rentang {lo:.2f}-{hi:.2f}%)')

    fig = go.Figure()
    fig.add_scatter(
        x=xs, y=ys, mode='lines', line=dict(color='#64748b', width=0.8),
        hoverinfo='skip', showlegend=False,
    )
    fig.add_scatter(
        x=frek['longitude'], y=frek['latitude'], mode='markers', showlegend=False,
        marker=dict(
            symbol='square', size=14, color=frek['frek_cool_night'],
            colorscale=[[0, '#0369a1'], [0.5, '#64748b'], [1, '#b45309']],
            cmin=10 - dev, cmax=10 + dev, cmid=10,
            colorbar=dict(title='% malam cool night', tickvals=[10 - dev, 10, 10 + dev],
                          ticktext=[f'{10 - dev:.2f}', '10 (harapan)', f'{10 + dev:.2f}']),
        ),
        customdata=frek['frek_cool_night'],
        hovertemplate='Lon %{x:.2f}, Lat %{y:.2f}<br>Cool night: %{customdata:.2f}%<extra></extra>',
    )
    fig.update_layout(
        xaxis_title='Bujur (°BT)',
        yaxis_title='Lintang (°)',
        yaxis=dict(scaleanchor='x', scaleratio=1),
    )
    st.plotly_chart(tata(fig, tinggi=500, margin_atas=20), theme=None, width='stretch')
    st.caption(
        'Frekuensi mendekati 10% di semua titik karena ambang dihitung per titik dan per hari kalender '
        'dengan persentil ke-10. Peta ini memeriksa konsistensi definisi, bukan membandingkan wilayah '
        'mana yang lebih dingin. Biru = di bawah 10%, abu-abu = 10%, kuning = di atas 10%.'
    )


# ============================================================
# Main
# ============================================================
def main():
    terapkan_tema()

    st.markdown(
        '<div class="app-header">'
        '<h1>Dashboard Cool Night Jawa Timur</h1>'
        '<p>Cool night: Tmin malam di bawah P10 lokal (per titik grid, jendela 5 hari). '
        'Data ERA5 malam 18.00-06.00 WIB, 1995-2026.</p></div>',
        unsafe_allow_html=True,
    )

    if 'halaman' not in st.session_state:
        st.session_state['halaman'] = MENU[0]
    st.sidebar.markdown('**Menu**')
    for item in MENU:
        st.sidebar.button(
            item, key=f'nav_{item}', width='stretch',
            type='primary' if st.session_state['halaman'] == item else 'secondary',
            on_click=lambda x=item: st.session_state.update(halaman=x),
        )
    halaman = st.session_state['halaman']

    wil = muat_wilayah()
    wilayah = sorted(wil['label'].unique())
    awal = next((i for i, x in enumerate(wilayah) if 'Surabaya' in x), 0)

    if halaman == MENU[0]:
        halaman_aktual(wil, wilayah, awal)
    elif halaman == MENU[1]:
        halaman_tren(muat_tren(), wilayah, awal)
    else:
        halaman_peta()


main()
