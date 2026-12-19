import json
from pathlib import Path

import joblib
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
    'Klimatologi harian': 'pred_klim',
    'Persistensi': 'pred_persist',
    'Persistensi anomali': 'pred_persist_a',
    'Linear Regression lag-1': 'pred_lr',
    'SARIMAX (harmonik + ARMA)': 'pred_sarimax',
}
MODEL_WARNA = {
    'Klimatologi harian': '#94a3b8',
    'Persistensi': '#a78bfa',
    'Persistensi anomali': '#14b8a6',
    'Linear Regression lag-1': '#f59e0b',
    'SARIMAX (harmonik + ARMA)': '#16a34a',
}
MENU = ['Aktual vs prediksi', 'Tren per wilayah', 'Peta frekuensi', 'Evaluasi model']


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


@st.cache_resource(show_spinner='Menyiapkan data dan prediksi (hanya sekali)...')
def muat_dfm():
    model = joblib.load(DATA / 'model_lr.joblib')
    fitur = json.load(open(DATA / 'fitur.json', encoding='utf-8'))
    dfm = pd.read_parquet(DATA / 'df_model.parquet')
    thr = pd.read_parquet(DATA / 'ambang_p10.parquet')

    dfm['night_date'] = pd.to_datetime(dfm['night_date'])
    dfm[KOORD] = dfm[KOORD].astype(float).round(3)
    thr[KOORD] = thr[KOORD].astype(float).round(3)

    # Baris ambang untuk tiap titik
    pid = thr[KOORD].reset_index(drop=True).reset_index().rename(columns={'index': 'pid'})
    dfm = dfm.merge(pid, on=KOORD, how='inner')
    arr = thr.iloc[:, 2:].to_numpy(float)

    # Hari kalender 1..365 (29 Feb dianggap 28 Feb, sama seperti notebook)
    doy = dfm['night_date'].dt.dayofyear.to_numpy()
    kabisat = dfm['night_date'].dt.is_leap_year.to_numpy()
    doy = np.where(kabisat & (doy > 59), doy - 1, doy)

    dfm['ambang'] = arr[dfm['pid'].to_numpy(), doy - 1].astype('float32')
    dfm['prediksi'] = model.predict(dfm[fitur]).astype('float32')
    return dfm[['night_date', *KOORD, TARGET, 'prediksi', 'ambang']]


@st.cache_data(show_spinner=False)
def ringkas_wilayah(lab, _dfm, _wil):
    """Rata-rata harian per wilayah dan jumlah titik yang cool night."""
    t = _wil.loc[_wil['label'] == lab, KOORD].drop_duplicates()
    d = _dfm.merge(t, on=KOORD)
    d = d.assign(akt=(d[TARGET] < d['ambang']).astype(int),
                 prd=(d['prediksi'] < d['ambang']).astype(int))
    return d.groupby('night_date').agg(
        tmin_night=(TARGET, 'mean'), prediksi=('prediksi', 'mean'), ambang=('ambang', 'mean'),
        n_akt=('akt', 'sum'), n_prd=('prd', 'sum'), n=('akt', 'size'))


@st.cache_resource(show_spinner=False)
def muat_eval():
    pe = siapkan_diwakili(pd.read_parquet(DATA / 'prediksi_eval.parquet'))
    pe['night_date'] = pd.to_datetime(pe['night_date'])
    pe['label'] = buat_label(pe)
    return pe


def baca_csv(nama):
    p = DATA / nama
    return pd.read_csv(p) if p.exists() else None


def info_wilayah(wil, lab):
    r = wil[wil['label'] == lab].iloc[0]
    if r['diwakili']:
        teks = ('Wilayah ini tidak memiliki titik ERA5 di dalamnya, jadi datanya memakai titik ERA5 '
                'terdekat dari pusat wilayah')
        jar = r.get('jarak_km', np.nan)
        if pd.notna(jar):
            teks += f' (sekitar {jar:.0f} km)'
        st.info(teks + '. Angkanya bukan pengukuran khusus wilayah ini dan bisa sama dengan wilayah di sekitarnya.')


# ============================================================
# Halaman 1: Aktual vs prediksi
# ============================================================
def halaman_hindcast(dfm, wil, wilayah, awal):
    c1, c2 = st.columns([2, 1])
    lab = c1.selectbox('Kabupaten/Kota', wilayah, index=awal, key='w1')
    g = ringkas_wilayah(lab, dfm, wil)
    tmin_d, tmax_d = g.index.min().date(), g.index.max().date()
    tgl = c2.date_input('Tanggal', value=tmax_d, min_value=tmin_d, max_value=tmax_d)
    info_wilayah(wil, lab)

    t = pd.Timestamp(tgl)
    if t not in g.index:
        st.warning(f'Tanggal tidak ada di data. Pilih antara {tmin_d} dan {tmax_d}.')
        return
    r, n = g.loc[t], int(g.loc[t, 'n'])
    n_akt, n_prd = int(r['n_akt']), int(r['n_prd'])

    st.subheader(f'{lab} · {t.date()}')
    st.caption(f'{n} titik ERA5')
    k = st.columns(4)
    kartu(k[0], 'Tmin aktual (ERA5)', f"{r['tmin_night']:.2f} °C", 'rata-rata titik')
    kartu(k[1], 'Tmin prediksi', f"{r['prediksi']:.2f} °C", f"selisih {r['prediksi'] - r['tmin_night']:+.2f} °C")
    kartu(k[2], 'Ambang P10 lokal', f"{r['ambang']:.2f} °C", 'hari kalender ini')
    kartu(k[3], 'Cool night', f'{n_akt}/{n} titik',
          (':red[**Ada cool night** · ' if n_akt else '') + f'prediksi: {n_prd}/{n} titik' + (']' if n_akt else ''))
    st.caption('Evaluasi historis (hindcast) terhadap data ERA5, bukan prakiraan ke depan. '
               'Ambang P10 pada halaman ini dihitung dari seluruh periode 1995-2026.')

    w = g.loc[t - pd.Timedelta(days=45): t + pd.Timedelta(days=45)]
    bawah = w[w['tmin_night'] < w['ambang']]
    ymin = float(w[['tmin_night', 'prediksi', 'ambang']].min().min())
    ymax = float(w[['tmin_night', 'prediksi', 'ambang']].max().max())
    fig = go.Figure()
    fig.add_scatter(x=w.index, y=w['tmin_night'], name='Aktual', line=dict(color=C_AKT, width=2))
    fig.add_scatter(x=w.index, y=w['prediksi'], name='Prediksi', line=dict(color=C_PRD, width=2))
    fig.add_scatter(x=w.index, y=w['ambang'], name='Ambang P10', line=dict(color=C_THR, width=1.5, dash='dash'))
    fig.add_scatter(x=bawah.index, y=bawah['tmin_night'], name='Di bawah ambang', mode='markers',
                    marker=dict(color=C_COOL, size=7))
    fig.add_scatter(x=[t, t], y=[ymin, ymax], mode='lines', name='Tanggal dipilih',
                    line=dict(color=C_COOL, width=1, dash='dot'))
    fig.update_layout(title='Tmin rata-rata wilayah, ±45 hari', yaxis_title='Tmin malam (°C)')
    st.plotly_chart(tata(fig), width='stretch')


def ringkas_eval(d, kol):
    """Rata-rata harian per wilayah dari prediksi_eval, plus jumlah titik cool night per model."""
    d = d.assign(akt=(d[TARGET] < d['thr_p10']).astype(int))
    agg = {'tmin': (TARGET, 'mean'), 'thr': ('thr_p10', 'mean'), 'n_akt': ('akt', 'sum'), 'n': ('akt', 'size')}
    for c in kol.values():
        d[f'n_{c}'] = (d[c] < d['thr_p10']).astype(int)
        agg[c] = (c, 'mean')
        agg[f'n_{c}'] = (f'n_{c}', 'sum')
    return d.groupby('night_date').agg(**agg)


def halaman_banding(wil, wilayah, awal):
    pe = muat_eval()
    kol_semua = {k: v for k, v in MODEL_KOL.items() if v in pe.columns}
    c1, c2 = st.columns([2, 1])
    lab = c1.selectbox('Kabupaten/Kota', wilayah, index=awal, key='w1b')
    d = pe[pe['label'] == lab]
    if d.empty:
        st.warning('Data evaluasi untuk wilayah ini tidak tersedia.')
        return
    default = [m for m in ('Linear Regression lag-1', 'SARIMAX (harmonik + ARMA)') if m in kol_semua]
    pilih = st.multiselect('Model yang dibandingkan', list(kol_semua), default=default, key='m1b')
    if not pilih:
        st.info('Pilih minimal satu model.')
        return
    kol = {m: kol_semua[m] for m in pilih}
    g = ringkas_eval(d, kol)
    tmin_d, tmax_d = g.index.min().date(), g.index.max().date()
    tgl = c2.date_input('Tanggal', value=tmax_d, min_value=tmin_d, max_value=tmax_d, key='t1b')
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
    st.caption('Evaluasi historis (hindcast), bukan prakiraan ke depan. Ambang P10 di tampilan ini dihitung dari '
               'data latih (≤2022), sama seperti halaman Evaluasi model.')


def halaman_aktual(wil, wilayah, awal):
    mode = st.radio('Tampilan', ['Bandingkan model, 2023-2026', 'Linear Regression, 1995-2026'],
                    horizontal=True, key='mode1')
    if mode.startswith('Bandingkan'):
        halaman_banding(wil, wilayah, awal)
    else:
        halaman_hindcast(muat_dfm(), wil, wilayah, awal)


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
# Halaman 4: Evaluasi model
# ============================================================
def metrik_wilayah(d, kol):
    y = d[TARGET].to_numpy(float)
    thr = d['thr_p10'].to_numpy(float)
    akt = d['cool_aktual'].to_numpy(float) == 1
    reg, cool = [], []
    for nama, c in kol.items():
        p = d[c].to_numpy(float)
        ok = ~np.isnan(p) & ~np.isnan(y)
        if ok.sum() == 0:
            continue
        e = p[ok] - y[ok]
        ss_tot = ((y[ok] - y[ok].mean()) ** 2).sum()
        reg.append({'Model': nama, 'MAE': np.abs(e).mean(), 'RMSE': np.sqrt((e ** 2).mean()),
                    'R²': 1 - (e ** 2).sum() / ss_tot if ss_tot > 0 else np.nan, 'Bias': e.mean()})
        ok2 = ok & ~np.isnan(thr)
        pc, ac = p[ok2] < thr[ok2], akt[ok2]
        tp, fp, fn = (pc & ac).sum(), (pc & ~ac).sum(), (~pc & ac).sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        bias_c = (p[ok2][ac] - y[ok2][ac]).mean() if ac.any() else np.nan
        cool.append({'Model': nama, 'Precision': prec, 'Recall': rec, 'F1': f1, 'Bias pada malam cool (°C)': bias_c})
    reg, cool = pd.DataFrame(reg), pd.DataFrame(cool)
    if 'Persistensi' in reg['Model'].values:
        ref = reg.loc[reg['Model'] == 'Persistensi', 'MAE'].iloc[0]
        reg['Skill MAE vs Persistensi'] = 1 - reg['MAE'] / ref
    return reg, cool


def tab_global():
    m = baca_csv('metrik_model.csv')
    if m is None:
        st.warning('File metrik_model.csv tidak ditemukan di folder data.')
        return
    lr = m[m['Model'].str.contains('Linear Regression') & (m['Subset'] == 'Uji 2026')]
    if not lr.empty:
        r = lr.iloc[0]
        st.markdown('**Linear Regression lag-1 pada data uji 2026**')
        k = st.columns(4)
        kartu(k[0], 'MAE', f"{r['MAE']:.3f} °C")
        kartu(k[1], 'RMSE', f"{r['RMSE']:.3f} °C")
        kartu(k[2], 'R²', f"{r['R2']:.3f}")
        if 'Skill MAE vs Persistensi' in r:
            kartu(k[3], 'Skill vs persistensi', f"{r['Skill MAE vs Persistensi']:.3f}", '> 0 berarti lebih baik')

    st.markdown('**Perbandingan semua model**')
    st.dataframe(m.round(3), hide_index=True, width='stretch')
    fig = go.Figure()
    for s in m['Subset'].unique():
        x = m[m['Subset'] == s]
        fig.add_bar(name=s, x=x['Model'], y=x['MAE'])
    fig.update_layout(barmode='group', title='MAE per model', yaxis_title='MAE (°C)')
    st.plotly_chart(tata(fig, 380), width='stretch')

    mu = baca_csv('mae_per_musim.csv')
    if mu is not None:
        mu = mu.set_index(mu.columns[0])
        fig = go.Figure()
        for c in mu.columns:
            fig.add_bar(name=c, x=mu.index, y=mu[c])
        fig.update_layout(barmode='group', title='MAE per musim (validasi + uji)', yaxis_title='MAE (°C)')
        st.plotly_chart(tata(fig, 380), width='stretch')

    cn = baca_csv('metrik_cool_night.csv')
    if cn is not None:
        st.markdown('**Deteksi cool night**')
        st.dataframe(cn.round(3), hide_index=True, width='stretch')
        st.caption('Ambang P10 pada evaluasi ini dihitung dari data latih (≤2022), bukan dari seluruh periode. '
                   'Bias negatif besar pada malam cool berarti model meremehkan kedinginan.')

    lag = baca_csv('perbandingan_lag.csv')
    if lag is not None:
        st.markdown('**Linear Regression: dengan lag vs tanpa lag**')
        kol = [c for c in ['Dataset', 'Model', 'MAE', 'RMSE', 'R2'] if c in lag.columns]
        st.dataframe(lag[kol].round(3), hide_index=True, width='stretch')


def tab_wilayah(d, kol):
    reg, cool = metrik_wilayah(d, kol)
    st.markdown(f'**Metrik regresi** · {d["night_date"].nunique()} malam, {len(d):,} baris'.replace(',', '.'))
    st.dataframe(reg.round(3), hide_index=True, width='stretch')
    st.markdown('**Deteksi cool night**')
    st.dataframe(cool.round(3), hide_index=True, width='stretch')
    st.caption('Ambang P10 dihitung dari data latih (≤2022).')


def tab_grafik(d, kol):
    nama = st.selectbox('Model untuk scatter dan residual', list(kol), index=list(kol).index('Linear Regression lag-1')
                        if 'Linear Regression lag-1' in kol else 0)
    c = kol[nama]
    x = d[[TARGET, c]].dropna()
    cA, cB = st.columns(2)

    s = x.sample(min(len(x), 6000), random_state=0)
    lo, hi = float(min(s[TARGET].min(), s[c].min())), float(max(s[TARGET].max(), s[c].max()))
    fig = go.Figure()
    fig.add_scattergl(x=s[TARGET], y=s[c], mode='markers', marker=dict(size=4, opacity=0.3, color=C_AKT),
                      showlegend=False)
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode='lines', line=dict(color=C_THR, dash='dash'), showlegend=False)
    fig.update_layout(title='Aktual vs prediksi', xaxis_title='Tmin aktual (°C)', yaxis_title='Tmin prediksi (°C)')
    cA.plotly_chart(tata(fig, 380), width='stretch')

    fig = go.Figure(go.Histogram(x=x[c] - x[TARGET], nbinsx=60, marker_color=C_AKT))
    fig.update_layout(title='Distribusi residual', xaxis_title='Prediksi - aktual (°C)', yaxis_title='Frekuensi')
    cB.plotly_chart(tata(fig, 380), width='stretch')

    kolom = [TARGET] + list(kol.values())
    harian = d.groupby('night_date')[kolom].mean()
    fig = go.Figure()
    fig.add_scatter(x=harian.index, y=harian[TARGET], name='Aktual (ERA5)', line=dict(color='black', width=2))
    for n_, c_ in kol.items():
        fig.add_scatter(x=harian.index, y=harian[c_], name=n_, line=dict(width=1), opacity=0.8)
    fig.update_layout(title='Rata-rata Tmin harian: aktual vs semua metode', yaxis_title='Tmin (°C)')
    st.plotly_chart(tata(fig, 440), width='stretch')


def halaman_evaluasi(wilayah_eval):
    pe = muat_eval()
    kol = {k: v for k, v in MODEL_KOL.items() if v in pe.columns}

    tabs = st.tabs(['Ringkasan global', 'Per wilayah', 'Grafik'])
    with tabs[0]:
        tab_global()

    with tabs[1]:
        f1, f2 = st.columns([2, 1])
        lab = f1.selectbox('Kabupaten/Kota', ['Semua wilayah'] + wilayah_eval, key='w4')
        sub = f2.radio('Periode', ['Uji 2026', 'Validasi'], horizontal=True, key='s4')
        d = pe[pe['subset'] == sub]
        d = d[~d['diwakili']] if lab == 'Semua wilayah' else d[d['label'] == lab]
        if d.empty:
            st.warning('Tidak ada data untuk pilihan ini.')
        else:
            if lab != 'Semua wilayah' and d['diwakili'].iloc[0]:
                st.info('Wilayah ini diwakili titik ERA5 terdekat, jadi metriknya sama dengan titik tersebut.')
            tab_wilayah(d, kol)
    with tabs[2]:
        g1, g2 = st.columns([2, 1])
        lab = g1.selectbox('Kabupaten/Kota', ['Semua wilayah'] + wilayah_eval, key='w5')
        sub = g2.radio('Periode', ['Uji 2026', 'Validasi'], horizontal=True, key='s5')
        d = pe[pe['subset'] == sub]
        d = d[~d['diwakili']] if lab == 'Semua wilayah' else d[d['label'] == lab]
        if d.empty:
            st.warning('Tidak ada data untuk pilihan ini.')
        else:
            tab_grafik(d, kol)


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
    elif halaman == MENU[2]:
        halaman_peta()
    else:
        halaman_evaluasi(wilayah)


main()
