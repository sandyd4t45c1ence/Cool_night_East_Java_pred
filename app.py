import json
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
C_AKT, C_PRD, C_THR, C_COOL = '#1f6feb', '#f59e0b', '#64748b', '#dc2626'
MODEL_KOL = {
    'Linear Regression lag-1': 'pred_lr',
    'SARIMAX (harmonik + ARMA)': 'pred_sarimax',
}
MODEL_WARNA = {
    'Linear Regression lag-1': '#f59e0b',
    'SARIMAX (harmonik + ARMA)': '#16a34a',
}
MENU = ['Aktual vs prediksi', 'Tren per wilayah', 'Peta frekuensi']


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


def tata(fig, tinggi=420):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=50, b=10), template='plotly_white',
                      legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0))
    return fig


def kartu(kolom, judul, nilai, ket=''):
    with kolom.container(border=True):
        st.metric(judul, nilai)
        if ket:
            st.caption(ket)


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
    gj = json.load(open(DATA / 'jawa.geojson', encoding='utf-8'))
    xs, ys = [], []
    for f in gj['features']:
        if f.get('properties', {}).get('NAME_1', PROV) != PROV:
            continue
        g = f['geometry']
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
        teks = ('Wilayah ini tidak memiliki titik ERA5 di dalamnya, jadi datanya memakai titik ERA5 '
                'terdekat dari pusat wilayah')
        jar = r.get('jarak_km', np.nan)
        if pd.notna(jar):
            teks += f' (sekitar {jar:.0f} km)'
        st.info(teks + '. Angkanya bukan pengukuran khusus wilayah ini dan bisa sama dengan wilayah di sekitarnya.')


def ringkas_eval(d, kol):
    """Rata-rata harian per wilayah dari prediksi_eval, plus jumlah titik cool night per model."""
    d = d.assign(akt=(d[TARGET] < d['thr_p10']).astype(int))
    agg = {'tmin': (TARGET, 'mean'), 'thr': ('thr_p10', 'mean'), 'n_akt': ('akt', 'sum'), 'n': ('akt', 'size')}
    for c in kol.values():
        d[f'n_{c}'] = (d[c] < d['thr_p10']).astype(int)
        agg[c] = (c, 'mean')
        agg[f'n_{c}'] = (f'n_{c}', 'sum')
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
        st.warning('Data evaluasi untuk wilayah ini tidak tersedia.')
        return
    g = ringkas_eval(d, kol)
    tmin_d, tmax_d = g.index.min().date(), g.index.max().date()
    tgl = c2.date_input('Tanggal', value=tmax_d, min_value=tmin_d, max_value=tmax_d, key='t1')
    info_wilayah(wil, lab)

    t = pd.Timestamp(tgl)
    if t not in g.index:
        st.warning(f'Tanggal tidak ada di data. Pilih antara {tmin_d} dan {tmax_d}.')
        return
    r, n = g.loc[t], int(g.loc[t, 'n'])
    st.subheader(f'{lab} · {t.date()}')
    st.caption(f'{n} titik ERA5 · periode validasi dan uji (2023-2026)')
    k = st.columns(3)
    kartu(k[0], 'Tmin aktual (ERA5)', f"{r['tmin']:.2f} °C", 'rata-rata titik')
    kartu(k[1], 'Ambang P10 lokal', f"{r['thr']:.2f} °C", 'dari data latih')
    kartu(k[2], 'Cool night aktual', f"{int(r['n_akt'])}/{n} titik",
          ':red[**Ada cool night**]' if r['n_akt'] else 'tidak ada')

    tabel = pd.DataFrame([{'Model': m, 'Tmin prediksi (°C)': r[c], 'Selisih thd aktual (°C)': r[c] - r['tmin'],
                           'Cool night diprediksi': f"{int(r[f'n_{c}'])}/{n} titik"} for m, c in kol.items()])
    st.dataframe(tabel.round(2), hide_index=True, width='stretch')

    w = g.loc[t - pd.Timedelta(days=45): t + pd.Timedelta(days=45)]
    bawah = w[w['tmin'] < w['thr']]
    kolom_y = ['tmin', 'thr'] + list(kol.values())
    ymin, ymax = float(w[kolom_y].min().min()), float(w[kolom_y].max().max())
    fig = go.Figure()
    fig.add_scatter(x=w.index, y=w['tmin'], name='Aktual', line=dict(color=C_AKT, width=2.4))
    for m, c in kol.items():
        fig.add_scatter(x=w.index, y=w[c], name=m, line=dict(color=MODEL_WARNA.get(m, C_PRD), width=1.6))
    fig.add_scatter(x=w.index, y=w['thr'], name='Ambang P10', line=dict(color=C_THR, width=1.5, dash='dash'))
    fig.add_scatter(x=bawah.index, y=bawah['tmin'], name='Di bawah ambang', mode='markers',
                    marker=dict(color=C_COOL, size=7))
    fig.add_scatter(x=[t, t], y=[ymin, ymax], mode='lines', name='Tanggal dipilih',
                    line=dict(color=C_COOL, width=1, dash='dot'))
    fig.update_layout(title='Tmin rata-rata wilayah, ±45 hari', yaxis_title='Tmin malam (°C)')
    st.plotly_chart(tata(fig, 460), width='stretch')
    st.caption('Evaluasi historis (hindcast), bukan prakiraan ke depan. Ambang P10 dihitung dari data latih (≤2022).')


# ============================================================
# Halaman 2: Tren per wilayah
# ============================================================
def halaman_tren(tren, wilayah, awal):
    lab = st.selectbox('Kabupaten/Kota', wilayah, index=awal, key='w2')
    wil = muat_wilayah()
    info_wilayah(wil, lab)
    s = tren[tren['label'] == lab].sort_values('night_date').set_index('night_date')[TARGET]
    if s.empty:
        st.warning('Data tren untuk wilayah ini tidak tersedia.')
        return
    fig = go.Figure()
    fig.add_scatter(x=s.index, y=s.values, name='Harian', line=dict(color=C_AKT, width=0.6), opacity=0.4)
    fig.add_scatter(x=s.index, y=s.rolling(30, min_periods=10).mean(), name='Rata-rata 30 hari',
                    line=dict(color=C_PRD, width=1.6))
    fig.add_scatter(x=s.index, y=s.rolling(365, min_periods=180).mean(), name='Rata-rata 365 hari',
                    line=dict(color='#0f172a', width=2.4))
    fig.update_layout(title=f'Tren Tmin malam | {lab}', yaxis_title='Tmin malam (°C)')
    st.plotly_chart(tata(fig, 460), width='stretch')


# ============================================================
# Halaman 3: Peta frekuensi
# ============================================================
def halaman_peta():
    frek = muat_frekuensi()
    xs, ys = garis_batas()
    lo, hi = frek['frek_cool_night'].min(), frek['frek_cool_night'].max()
    fig = go.Figure()
    fig.add_scatter(x=xs, y=ys, mode='lines', line=dict(color='#334155', width=0.6),
                    hoverinfo='skip', showlegend=False)
    fig.add_scatter(x=frek['longitude'], y=frek['latitude'], mode='markers', showlegend=False,
                    marker=dict(symbol='square', size=14, color=frek['frek_cool_night'], colorscale='Blues',
                                cmin=lo, cmax=hi, colorbar=dict(title='% malam cool night')),
                    customdata=frek['frek_cool_night'],
                    hovertemplate='Lon %{x:.2f}, Lat %{y:.2f}<br>Cool night: %{customdata:.2f}%<extra></extra>')
    fig.update_layout(title=f'Frekuensi cool night per titik, 1995-2026 (rentang {lo:.2f}-{hi:.2f}%)',
                      xaxis_title='Bujur (°BT)', yaxis_title='Lintang (°)',
                      yaxis=dict(scaleanchor='x', scaleratio=1))
    st.plotly_chart(tata(fig, 520), width='stretch')
    st.caption('Frekuensi mendekati 10% di semua titik karena ambang dihitung per titik dan per hari kalender '
               'dengan persentil ke-10. Peta ini memeriksa konsistensi definisi, bukan membandingkan wilayah '
               'mana yang lebih dingin.')


# ============================================================
# Main
# ============================================================
def main():
    st.markdown(
        '<div style="background:#0f172a;padding:18px 22px;border-radius:10px;margin-bottom:12px">'
        '<h2 style="margin:0 0 4px;color:#fff">Dashboard Cool Night Jawa Timur</h2>'
        '<p style="margin:0;font-size:.92rem;color:#cbd5e1">Cool night: Tmin malam di bawah P10 lokal '
        '(per titik grid, jendela 5 hari). Data ERA5 malam 18.00-06.00 WIB, 1995-2026.</p></div>',
        unsafe_allow_html=True)

    halaman = st.sidebar.radio('Menu', MENU)
    st.sidebar.caption('* = wilayah tanpa titik ERA5 di dalamnya, diwakili titik terdekat dari pusat wilayah.')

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
