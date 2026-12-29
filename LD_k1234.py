# ================================================================
# LD_k1234 — Classificazione 4-k + volumi/densità + analisi L/D
# Traduzione completa con tutti i grafici e tabelle degli script MATLAB
#
# Parametri da cambiare in cima:
#   shot        → 'central'  (pico1.xlsx) | 'glancing' (Pico2.xlsx)
#   size_method → 'mass'     (soglie fisse g) | 'Lc' (percentili)
# ================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

os.chdir('/Users/alessandrorossi/Desktop/PYTHON')

# ================================================================
# PARAMETRI UTENTE — cambia solo qui
# ================================================================
shot        = 'glancing'   # 'central' o 'glancing'
size_method = 'm'        # 'mass' o 'Lc'

if shot == 'central':
    filename   = 'pico1.xlsx'
    shot_label = 'Central shot'
else:
    filename   = 'Pico2.xlsx'
    shot_label = 'Glancing shot'

# ================================================================
# 0) PARAMETRI FISICI E COEFFICIENTI k1-k4
# I coefficienti cambiano tra i due metodi di classificazione taglia
# ================================================================
if size_method == 'Lc':
    K_large  = [0.05, 0.50, 0.30, 0.30]
    K_medium = [0.35, 0.50, 0.20, 0.20]
    K_small  = [0.45, 0.60, 0.10, 0.30]
else:  # mass
    K_large  = [0.10, 0.50, 0.50, 0.90]
    K_medium = [0.05, 0.50, 0.40, 0.30]
    K_small  = [0.45, 0.50, 0.20, 0.20]

rho_mean_nasa      = 2700
rho_min_nasa       = 2000
rho_max_nasa       = 6000
rho_global_min_cap = 500
rho_global_max_cap = 9000

# ================================================================
# 1) MATERIALI E DENSITÀ PLAUSIBILI
# ================================================================
material_patterns = [
    ['plastica', 'pla', 'plastic', 'pet'],
    ['elettronica', 'elett', 'elect', 'pcb', 'electron'],
    ['alluminio', 'aluminium', 'alu', 'aluminum'],
    ['acciaio', 'steel'],
    ['ferro', 'iron'],
    ['nastro', 'tape'],
]
material_rho = [
    [900,  1400],
    [1200, 3000],
    [2600, 2900],
    [7800, 8900],
    [7600, 7900],
    [900,  1600],
]
group_map   = [1, 2, 3, 3, 3, 4]
group_names = ['Plastic', 'Electronic', 'Metal', 'Tape', 'Other']
colors_plot = [
    [0.0,  0.45, 0.74],
    [0.85, 0.33, 0.10],
    [0.20, 0.60, 0.20],
    [0.49, 0.18, 0.56],
]

# ================================================================
# 2) LETTURA DATI
# ================================================================
T    = pd.read_excel(filename)
cols = [c.lower() for c in T.columns]

def findcol(names):
    for name in names:
        if name.lower() in cols:
            return cols.index(name.lower())
    return None

idx_w1   = findcol(['w1', 'w_1'])
idx_w2   = findcol(['w2', 'w_2'])
idx_w3   = findcol(['w3', 'w_3'])
idx_Lc   = findcol(['lc', 'l_c', 'lunghezza'])
idx_m    = findcol(['m', 'massa', 'm_g'])
idx_mat  = findcol(['materiale', 'material', 'mat', 'material_type'])
idx_tipo = findcol(['tipo', 'tipo_visivo', 'tipo_visual'])

if any(i is None for i in [idx_w1, idx_w2, idx_w3, idx_m]):
    raise ValueError('File Excel incompleto: servono w1, w2, w3, m.')

w1_mm = T.iloc[:, idx_w1].values.astype(float)
w2_mm = T.iloc[:, idx_w2].values.astype(float)
w3_mm = T.iloc[:, idx_w3].values.astype(float)
m_g   = T.iloc[:, idx_m].values.astype(float)

if idx_Lc is not None:
    Lc = T.iloc[:, idx_Lc].values.astype(float)
else:
    Lc = np.mean(np.stack([w1_mm, w2_mm, w3_mm], axis=1), axis=1)

mat_raw = (T.iloc[:, idx_mat].astype(str).values
           if idx_mat is not None
           else np.array(['unknown'] * len(T)))

tipo_visivo = (T.iloc[:, idx_tipo].astype(str).values
               if idx_tipo is not None
               else np.array(['unknown'] * len(T)))

# Pulizia righe non valide
valid = (~np.isnan(w1_mm) & ~np.isnan(w2_mm) & ~np.isnan(w3_mm)
         & ~np.isnan(Lc) & (m_g > 0))
w1_mm, w2_mm, w3_mm  = w1_mm[valid], w2_mm[valid], w3_mm[valid]
Lc, m_g               = Lc[valid], m_g[valid]
mat_raw, tipo_visivo  = mat_raw[valid], tipo_visivo[valid]
N = len(m_g)
print(f'Frammenti validi: {N} ({size_method}-based classification)')

# ================================================================
# 3) CLASSIFICAZIONE TAGLIA
# ================================================================
if size_method == 'Lc':
    Lc_large  = np.percentile(Lc, 80)
    Lc_medium = np.percentile(Lc, 35)
    taglia = np.where(Lc >= Lc_large, 'Large',
             np.where(Lc >= Lc_medium, 'Medium', 'Small'))
    print(f'Soglie Lc: Small < {Lc_medium:.2f} mm, Large > {Lc_large:.2f} mm')
else:
    taglia = np.where(m_g > 0.1000, 'Large',
             np.where(m_g >= 0.0050, 'Medium', 'Small'))

print(f'Taglie: Large={np.sum(taglia=="Large")} '
      f'Medium={np.sum(taglia=="Medium")} '
      f'Small={np.sum(taglia=="Small")}')

# ================================================================
# 4) CLASSIFICAZIONE GEOMETRICA 4-k
# ================================================================
def classify_4k(w1, w2, w3, Lc, k1, k2, k3, k4):
    if (k1 * w1 < w2) and (k3 * w2 > w3):
        return 'Plate'
    elif (k4 * w1 > w2) and (k2 * Lc < w1):
        return 'Cylinder'
    else:
        return 'Sphere'

K_by_size = {'Large': K_large, 'Medium': K_medium, 'Small': K_small}

geom = np.empty(N, dtype=object)
for i in range(N):
    k = K_by_size[taglia[i]]
    geom[i] = classify_4k(w1_mm[i], w2_mm[i], w3_mm[i], Lc[i],
                           k[0], k[1], k[2], k[3])

print('\nConteggio geometrie:')
for g in ['Plate', 'Cylinder', 'Sphere']:
    print(f'  {g}: {np.sum(geom == g)} ({100*np.sum(geom==g)/N:.1f}%)')

# ================================================================
# 5) VOLUMI GEOMETRICI E DENSITÀ
# ================================================================
w1 = w1_mm * 1e-3;  w2 = w2_mm * 1e-3;  w3 = w3_mm * 1e-3
m_kg = m_g * 1e-3

V_geom = np.zeros(N)
for i in range(N):
    if geom[i] == 'Plate':
        V_geom[i] = w1[i] * w2[i] * w3[i]
    elif geom[i] == 'Cylinder':
        r = (w2[i] + w3[i]) / 4
        V_geom[i] = np.pi * r**2 * w1[i]
    elif geom[i] == 'Sphere':
        R = (w1[i] + w2[i] + w3[i]) / 6
        V_geom[i] = (4/3) * np.pi * R**3

mat_low     = np.array([m.lower() for m in mat_raw])
rho_min_arr = np.zeros(N)
rho_max_arr = np.zeros(N)
mat_group   = np.zeros(N, dtype=int)

for i in range(N):
    matched = False
    for p, patterns in enumerate(material_patterns):
        for pat in patterns:
            if pat and pat in mat_low[i]:
                rho_min_arr[i] = material_rho[p][0]
                rho_max_arr[i] = material_rho[p][1]
                mat_group[i]   = group_map[p]
                matched = True
                break
        if matched:
            break
    if not matched:
        rho_min_arr[i] = 1000;  rho_max_arr[i] = 5000;  mat_group[i] = 5

rho_min_arr = np.maximum(rho_min_arr, rho_global_min_cap)
rho_max_arr = np.minimum(rho_max_arr, rho_global_max_cap)

V_mean_nasa    = m_kg / rho_mean_nasa
V_max_possible = m_kg / rho_min_arr

V_final   = np.zeros(N)
rho_final = np.zeros(N)

for i in range(N):
    Vi = V_geom[i]
    if Vi <= 0 or not np.isfinite(Vi):
        k = 1.0
    else:
        k_low  = V_mean_nasa[i] / Vi
        k_high = V_max_possible[i] / Vi
        k = np.clip(k_low, 1.0, k_high) if k_low <= k_high else min(1.0, k_high)
    V_final[i]   = k * Vi
    rho_final[i] = m_kg[i] / V_final[i] if V_final[i] > 0 else np.nan

# ================================================================
# 6) GRAFICO DENSITÀ vs Lc PER MATERIALE
# ================================================================
fig, ax = plt.subplots(figsize=(9, 5))
for g in np.unique(mat_group):
    idx  = mat_group == g
    col  = colors_plot[min(g - 1, 3)]
    name = group_names[g - 1] if g <= len(group_names) else 'Other'
    ax.scatter(Lc[idx], rho_final[idx], s=35, color=col,
               edgecolors='k', linewidths=0.5,
               label=f'{name} (N={np.sum(idx)})')
ax.axhline(rho_global_min_cap, linestyle='--', color='gray',  linewidth=1.2,
           label=f'ρ_min = {rho_global_min_cap} kg/m³')
ax.axhline(rho_mean_nasa,      linestyle='-.', color='black', linewidth=1.2,
           label=f'ρ_mean = {rho_mean_nasa} kg/m³')
ax.axhline(rho_global_max_cap, linestyle='-',  color='red',   linewidth=1.4,
           label=f'ρ_max = {rho_global_max_cap} kg/m³')
ax.set_xscale('log');  ax.set_yscale('log')
ax.set_xlabel(r'$L_c$ [mm]', fontsize=18)
ax.set_ylabel(r'$\rho$ [kg/m³]', fontsize=18)
ax.set_title(rf'$\rho$ vs $L_c$ — {shot_label} ({size_method})', fontsize=20)
ax.legend(loc='upper right', fontsize=11);  ax.grid(True)
plt.tight_layout();  plt.show()

# ================================================================
# 7) CALCOLO L, D, L/D E BANDE MIN/MAX
# ================================================================
L  = np.full(N, np.nan)
D  = np.full(N, np.nan)
LD = np.full(N, np.nan)

for i in range(N):
    Vi = V_final[i]
    if geom[i] == 'Plate' and w1[i] > 0 and w2[i] > 0:
        L[i] = 4 * Vi / (np.pi * w1[i] * w2[i])
        D[i] = np.sqrt(w1[i] * w2[i])
    elif geom[i] == 'Sphere' and w2[i] > 0:
        L[i] = w2[i]
        D[i] = np.sqrt(4 * Vi / (np.pi * w2[i]))
    elif geom[i] == 'Cylinder' and w1[i] > 0:
        L[i] = w1[i]
        D[i] = np.sqrt(4 * Vi / (np.pi * w1[i]))
    if np.isfinite(D[i]) and D[i] > 0:
        LD[i] = L[i] / D[i]

LD_min = np.full(N, np.nan)
LD_max = np.full(N, np.nan)

for i in range(N):
    Vmin = m_kg[i] / rho_max_nasa
    Vmax = m_kg[i] / rho_min_nasa
    if geom[i] == 'Plate' and w1[i] > 0 and w2[i] > 0:
        Dval      = np.sqrt(w1[i] * w2[i])
        LD_min[i] = 4 * Vmin / (np.pi * w1[i] * w2[i]) / Dval
        LD_max[i] = 4 * Vmax / (np.pi * w1[i] * w2[i]) / Dval
    elif geom[i] == 'Sphere' and w2[i] > 0:
        LD_min[i] = w2[i] / np.sqrt(4 * Vmax / (np.pi * w2[i]))
        LD_max[i] = w2[i] / np.sqrt(4 * Vmin / (np.pi * w2[i]))
    elif geom[i] == 'Cylinder' and w1[i] > 0:
        LD_min[i] = w1[i] / np.sqrt(4 * Vmax / (np.pi * w1[i]))
        LD_max[i] = w1[i] / np.sqrt(4 * Vmin / (np.pi * w1[i]))

swap = LD_min > LD_max
LD_min[swap], LD_max[swap] = LD_max[swap].copy(), LD_min[swap].copy()

# ================================================================
# SETUP BINS PER TUTTI I GRAFICI L/D (scala log)
# ================================================================
LD_valid_all = LD[np.isfinite(LD) & (LD > 0)]
if len(LD_valid_all) == 0:
    raise ValueError('Nessun L/D valido.')

ld_min   = max(LD_valid_all.min(), 1e-4)
ld_max   = LD_valid_all.max()
edges    = np.logspace(np.log10(ld_min), np.log10(ld_max), 80)
centers_all = np.sqrt(edges[:-1] * edges[1:])  # centri geometrici in scala log

materials_list = ['Plastic', 'Electronic', 'Metal', 'Tape']
masks_list     = [mat_group == k for k in range(1, 5)]
geom_types     = ['Plate', 'Sphere', 'Cylinder']

# ================================================================
# 8) DISTRIBUZIONE L/D TOTALE
# ================================================================
counts_all_hist, _ = np.histogram(LD_valid_all, bins=edges)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(centers_all, counts_all_hist, 'k-', linewidth=2.2)
ax.set_xscale('log')
ax.set_xlabel(r'$L/D$', fontsize=18)
ax.set_ylabel('Fragment count', fontsize=18)
ax.set_title(rf'Shape Distribution | all fragments | {shot_label}', fontsize=20)
ax.grid(True);  plt.tight_layout();  plt.show()

# ================================================================
# 9) DISTRIBUZIONE L/D PER MATERIALE
# ================================================================
fig, ax = plt.subplots(figsize=(9, 5))
for k, (mat_name, mask) in enumerate(zip(materials_list, masks_list)):
    sel = mask & np.isfinite(LD) & (LD > 0)
    if np.sum(sel) < 5:
        continue
    counts_k, _ = np.histogram(LD[sel], bins=edges)
    ax.plot(centers_all, counts_k, linewidth=1.8,
            color=colors_plot[k], label=mat_name)
ax.set_xscale('log')
ax.set_xlabel(r'$L/D$', fontsize=18)
ax.set_ylabel('Fragment count', fontsize=18)
ax.set_title(rf'Shape Distribution by material | {shot_label}', fontsize=20)
ax.legend(loc='best', fontsize=14);  ax.grid(True)
plt.tight_layout();  plt.show()

# ================================================================
# 10) DISTRIBUZIONE L/D PER GEOMETRIA (suddivisa per materiale)
# ================================================================
for g in geom_types:
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, (mat_name, mask) in enumerate(zip(materials_list, masks_list)):
        sel = mask & (geom == g) & np.isfinite(LD) & (LD > 0)
        if np.sum(sel) < 5:
            continue
        counts_k, _ = np.histogram(LD[sel], bins=edges)
        ax.plot(centers_all, counts_k, linewidth=2,
                color=colors_plot[k],
                label=f'{mat_name} (N={np.sum(sel)})')
    ax.set_xscale('log')
    ax.set_xlabel(r'$L/D$', fontsize=18)
    ax.set_ylabel('Fragment count', fontsize=18)
    ax.set_title(rf'Shape Distribution for {g} | {shot_label}', fontsize=20)
    ax.legend(loc='best', fontsize=14);  ax.grid(True)
    plt.tight_layout();  plt.show()

# ================================================================
# 11) CONFRONTO TOTALE PER GEOMETRIA con soglie 0.3 e 3
# ================================================================
fig, ax = plt.subplots(figsize=(9, 5))
cols_geom = plt.cm.Set1(np.linspace(0, 0.8, len(geom_types)))
for g, col in zip(geom_types, cols_geom):
    sel = np.isfinite(LD) & (LD > 0) & (geom == g)
    if np.sum(sel) < 5:
        continue
    counts_g, _ = np.histogram(LD[sel], bins=edges)
    ax.plot(centers_all, counts_g, linewidth=2.2, color=col,
            label=f'{g} (N={np.sum(sel)})')
ax.axvline(0.3, color='r', linestyle='--', linewidth=1.4, label='Threshold low (0.3)')
ax.axvline(3.0, color='r', linestyle='--', linewidth=1.4, label='Threshold high (3.0)')
ax.set_xscale('log')
ax.set_xlabel(r'$L/D$', fontsize=18)
ax.set_ylabel('Fragment count', fontsize=18)
ax.set_title(rf'Total shape distribution by geometry | {shot_label}', fontsize=20)
ax.legend(loc='best', fontsize=14);  ax.grid(True)
plt.tight_layout();  plt.show()

# ================================================================
# 12) PER SINGOLO MATERIALE — suddiviso per geometrie (iniziale)
# ================================================================
for k, (mat_name, mask) in enumerate(zip(materials_list, masks_list)):
    mask_mat = mask & np.isfinite(LD) & (LD > 0)
    if np.sum(mask_mat) < 10:
        continue
    fig, ax = plt.subplots(figsize=(9, 5))
    for g, col in zip(geom_types, cols_geom):
        sel = mask_mat & (geom == g)
        if np.sum(sel) < 5:
            continue
        counts_g, _ = np.histogram(LD[sel], bins=edges)
        ax.plot(centers_all, counts_g, linewidth=2, color=col,
                label=f'{g} (N={np.sum(sel)})')
    ax.set_xscale('log')
    ax.set_xlabel(r'$L/D$', fontsize=18)
    ax.set_ylabel('Fragment count', fontsize=18)
    ax.set_title(rf'Shape distribution for {mat_name} | {shot_label}', fontsize=20)
    ax.legend(loc='best', fontsize=14);  ax.grid(True)
    plt.tight_layout();  plt.show()

# ================================================================
# 13) RICLASSIFICAZIONE L/D-BASED (soglie 0.3 e 3)
# ================================================================
thr_low  = 0.3
thr_high = 3.0
geom_re  = geom.copy()
changed  = 0

for i in range(N):
    if not np.isfinite(LD[i]):
        continue
    if LD[i] < thr_low:
        new_g = 'Plate'
    elif LD[i] > thr_high:
        new_g = 'Cylinder'
    else:
        new_g = 'Sphere'
    if new_g != geom[i]:
        geom_re[i] = new_g
        changed += 1

print(f'\nRiassegnati {changed} frammenti su {N} ({100*changed/N:.1f}%) basato su LD thresholds')

# ================================================================
# 14) GRAFICI RIALLOCAZIONE (stable / wrong / new + bande)
# ================================================================
moved     = geom_re != geom
col_stable = [0.0,  0.45, 0.74]
col_wrong  = [0.85, 0.10, 0.10]
col_new    = [0.0,  0.70, 0.0]

for k, (mat_name, mask) in enumerate(zip(materials_list, masks_list)):
    for g in geom_types:
        sel_stable = mask & (geom == g) & ~moved & np.isfinite(LD) & (LD > 0)
        sel_moved  = mask & (geom == g) & moved  & np.isfinite(LD) & (LD > 0)
        sel_new    = mask & (geom_re == g)        & np.isfinite(LD) & (LD > 0)

        if np.sum(sel_stable) < 3 and np.sum(sel_moved) < 3 and np.sum(sel_new) < 3:
            continue

        fig, ax = plt.subplots(figsize=(9, 5))
        if np.sum(sel_stable) > 3:
            c, _ = np.histogram(LD[sel_stable], bins=edges)
            ax.plot(centers_all, c, '-', linewidth=2, color=col_stable, label='Right')
        if np.sum(sel_moved) > 3:
            c, _ = np.histogram(LD[sel_moved], bins=edges)
            ax.plot(centers_all, c, '-', linewidth=2, color=col_wrong, label='Wrong')
        if np.sum(sel_new) > 3:
            c_nom, _ = np.histogram(LD[sel_new],     bins=edges)
            c_min, _ = np.histogram(LD_min[sel_new], bins=edges)
            c_max, _ = np.histogram(LD_max[sel_new], bins=edges)
            ax.plot(centers_all, c_nom, '--', linewidth=2,   color=col_new,             label='New')
            ax.plot(centers_all, c_min, ':',  linewidth=1.2, color=[c*0.6 for c in col_new], label='New min')
            ax.plot(centers_all, c_max, ':',  linewidth=1.2, color=[min(c*1.4,1) for c in col_new], label='New max')
        ax.set_xscale('log')
        ax.set_xlabel(r'$L/D$', fontsize=18)
        ax.set_ylabel('Fragment count', fontsize=18)
        ax.set_title(rf'{mat_name} | {g} | {shot_label}', fontsize=20)
        ax.legend(loc='best', fontsize=14);  ax.grid(True)
        plt.tight_layout();  plt.show()

# ================================================================
# 15) DISTRIBUZIONI L/D DOPO RIALLOCAZIONE per geometria
# ================================================================
for g in geom_types:
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, (mat_name, mask) in enumerate(zip(materials_list, masks_list)):
        sel = mask & (geom_re == g) & np.isfinite(LD) & (LD > 0)
        if np.sum(sel) < 5:
            continue
        c, _ = np.histogram(LD[sel], bins=edges)
        ax.plot(centers_all, c, linewidth=1.8,
                color=colors_plot[k],
                label=f'{mat_name} (N={np.sum(sel)})')
    ax.set_xscale('log')
    ax.set_xlabel(r'$L/D$', fontsize=18)
    ax.set_ylabel('Fragment count', fontsize=18)
    ax.set_title(rf'Shape distribution for {g} | new | {shot_label}', fontsize=20)
    ax.legend(loc='best', fontsize=14);  ax.grid(True)
    plt.tight_layout();  plt.show()

# Distribuzione complessiva dopo riallocazione
fig, ax = plt.subplots(figsize=(9, 5))
for k, (mat_name, mask) in enumerate(zip(materials_list, masks_list)):
    sel = mask & np.isfinite(LD) & (LD > 0)
    if np.sum(sel) < 5:
        continue
    c, _ = np.histogram(LD[sel], bins=edges)
    ax.plot(centers_all, c, linewidth=2,
            color=colors_plot[k], label=f'{mat_name} (N={np.sum(sel)})')
ax.set_xscale('log')
ax.set_xlabel(r'$L/D$', fontsize=18)
ax.set_ylabel('Fragment count', fontsize=18)
ax.set_title(rf'Shape distribution by materials | new | {shot_label}', fontsize=20)
ax.legend(loc='best', fontsize=14);  ax.grid(True)
plt.tight_layout();  plt.show()

# ================================================================
# 16) DENSITÀ vs MASSA per geometria
# ================================================================
fig, ax = plt.subplots(figsize=(9, 5))
for g, col in zip(geom_types, cols_geom):
    sel = (geom == g) & np.isfinite(rho_final) & (m_g > 0)
    ax.scatter(m_g[sel], rho_final[sel], s=20, color=col, label=g)
ax.axhline(rho_global_min_cap, linestyle='--', color='gray',  linewidth=1.2,
           label=f'ρ_min = {rho_global_min_cap}')
ax.axhline(rho_mean_nasa,      linestyle='-.', color='black', linewidth=1.2,
           label=f'ρ_mean = {rho_mean_nasa}')
ax.axhline(rho_global_max_cap, linestyle='-',  color='red',   linewidth=1.4,
           label=f'ρ_max = {rho_global_max_cap}')
ax.set_xscale('log');  ax.set_yscale('log')
ax.set_xlabel(r'$m$ [g]', fontsize=13)
ax.set_ylabel(r'$\rho$ [kg/m³]', fontsize=13)
ax.set_title(r'$\rho$ vs $m$', fontsize=15)
ax.legend(loc='upper right', fontsize=11);  ax.grid(True)
plt.tight_layout();  plt.show()

# ================================================================
# 17) REPORT TESTUALE — materiali e geometrie
# ================================================================
def format_ratio(val):
    if not np.isfinite(val) or val <= 0:
        return 'NaN'
    if abs(val - 1) < 0.15:
        return '1:1'
    if val < 1:
        x = round(1 / val)
        return f'1:{x}' if x <= 1000 else '1:>1000'
    else:
        x = round(val)
        return f'{x}:1' if x <= 1000 else '>1000:1'

print('\n--- Conteggio materiali ---')
for g in np.unique(mat_group):
    name = group_names[g - 1] if g <= len(group_names) else 'Other'
    print(f'  {name:<12} : {np.sum(mat_group==g)} ({100*np.sum(mat_group==g)/N:.1f}%)')

print('\n--- Conteggio geometrie ---')
for g in np.unique(geom):
    print(f'  {g:<12} : {np.sum(geom==g)} ({100*np.sum(geom==g)/N:.1f}%)')

# ================================================================
# 18) PICCHI L/D PER MATERIALI E TOTALE
# ================================================================
print('\n--- Picchi L/D per materiali e totale ---')
all_masks  = masks_list + [np.ones(N, dtype=bool)]
all_names  = materials_list + ['Totale']

for mat_name, mask in zip(all_names, all_masks):
    sel  = mask & np.isfinite(LD) & (LD > 0)
    nsel = np.sum(sel)
    if nsel < 5:
        print(f'  {mat_name:<12} : pochi frammenti (N={nsel})')
        continue
    counts, _ = np.histogram(LD[sel], bins=edges)
    peaks, _  = find_peaks(counts, prominence=max(counts) * 0.05)
    if len(peaks) == 0:
        peaks = np.argsort(counts)[-3:][::-1]
    peaks = np.sort(peaks)
    LD_peaks   = centers_all[peaks]
    ratios_str = ', '.join([format_ratio(x) for x in LD_peaks])
    print(f'  {mat_name:<12} : N={nsel:4d}  Picchi L/D ~ {ratios_str}')

# ================================================================
# 19) PICCHI L/D PER GEOMETRIE (iniziale e riallocata)
# ================================================================
print('\n--- Picchi L/D per GEOMETRIE (iniziale & nuova) ---')
for g in geom_types:
    for label, g_arr in [('iniz', geom), ('new', geom_re)]:
        sel = (g_arr == g) & np.isfinite(LD) & (LD > 0)
        if np.sum(sel) < 5:
            continue
        counts, _ = np.histogram(LD[sel], bins=edges)
        peaks, _  = find_peaks(counts, prominence=max(counts) * 0.05)
        if len(peaks) == 0:
            peaks = np.argsort(counts)[-3:][::-1]
        LD_peaks   = centers_all[np.sort(peaks)]
        ratios_str = ', '.join([format_ratio(x) for x in LD_peaks])
        print(f'  {g:>8} ({label}) : N={np.sum(sel):4d}  Picchi ~ {ratios_str}')

# ================================================================
# 20) TABELLA PICCHI L/D per MATERIALE e FORMA (iniziale e riallocata)
# ================================================================
edges_lin   = np.linspace(LD[LD > 0].min(), np.nanmax(LD), 100)
centers_lin = (edges_lin[:-1] + edges_lin[1:]) / 2

for label, g_arr in [('INIZIALE', geom), ('RIALLOCATA', geom_re)]:
    print(f'\n=== Geometria {label} ===')
    print(f'{"Materiale":<12} | {"Plate":<10} | {"Sphere":<10} | {"Cylinder":<10}')
    print('-' * 48)
    for k, mat_name in enumerate(materials_list + ['Other'], start=1):
        row = [f'{mat_name:<12}']
        mask_mat = (mat_group == k) & np.isfinite(LD) & (LD > 0)
        for g in geom_types:
            sel = mask_mat & (g_arr == g)
            if np.sum(sel) < 10:
                row.append(f'{"  -":<10}')
            else:
                c, _ = np.histogram(LD[sel], bins=edges_lin)
                LD_peak = centers_lin[np.argmax(c)]
                row.append(f'{format_ratio(LD_peak):<10}')
        print(' | '.join(row))

# ================================================================
# 21) CONFRONTO CON GEOMETRIA DAL FILE EXCEL
# ================================================================
print('\n--- Confronto tra geometria Excel e geometria riallocata ---')
try:
    T_check  = pd.read_excel(filename)
    cols_chk = [c.lower() for c in T_check.columns]
    idx_geom = next((i for i, c in enumerate(cols_chk)
                     if any(k in c for k in ['geom', 'forma', 'tipo'])), None)
    if idx_geom is None:
        print('⚠️  Nessuna colonna geometria trovata nel file Excel.')
    else:
        geom_excel_raw = T_check.iloc[valid, idx_geom].astype(str).values
        geom_excel = np.array([s.strip().lower() for s in geom_excel_raw])
        # Normalizza sinonimi
        for src, dst in [('piastra','plate'),('plate','plate'),('piatto','plate'),
                          ('nugget','sphere'),('sphere','sphere'),
                          ('cilind','cylinder'),('cyl','cylinder')]:
            geom_excel = np.where(np.array([src in g for g in geom_excel]), dst, geom_excel)
        geom_re_low = np.array([g.lower() for g in geom_re])
        same = geom_excel == geom_re_low
        perc = 100 * np.sum(same) / len(same)
        print(f'Matching totale: {perc:.2f}% ({np.sum(same)} su {len(same)} frammenti)')
        for g in np.unique(geom_excel):
            mask = geom_excel == g
            if np.sum(mask) == 0:
                continue
            perc_g = 100 * np.sum(geom_re_low[mask] == g) / np.sum(mask)
            print(f'  {g:<10} : {perc_g:.2f}% ({np.sum(geom_re_low[mask]==g)}/{np.sum(mask)})')
except Exception as e:
    print(f'Errore nel confronto geometria Excel: {e}')

# ================================================================
# 22) ANALISI MISMATCH tra 4k e riallocata
# ================================================================
print('\n===== ANALISI MISMATCH GEOMETRIE =====')
geom_low    = np.array([g.lower() for g in geom])
geom_re_low = np.array([g.lower() for g in geom_re])
diff_4k_re  = np.where(geom_low != geom_re_low)[0]

if len(diff_4k_re) == 0:
    print('✅ Tutti i frammenti coincidono tra 4k e riallocata.')
else:
    for ii in diff_4k_re:
        print(f'Frammento #{ii+1}: {geom[ii]} → {geom_re[ii]}  (4k → Riallocata)')
    print(f'Totale mismatch: {len(diff_4k_re)} su {N} ({100*len(diff_4k_re)/N:.2f}%)')

match_4k_re = 100 * (1 - len(diff_4k_re) / N)
print(f'\nMatching 4k–Riallocata: {match_4k_re:.2f}%')

# ================================================================
# 23) CONFRONTO L/D REALE vs NASA-STYLE per materiali
# ================================================================
print('\n--- Confronto distribuzione L/D: reale vs modello NASA ---')

rho_low  = 1500;  rho_med = 3000;  rho_high = 7000

rho_nasa_val = np.where(np.isin(mat_group, [1, 4]), rho_low,
               np.where(mat_group == 2, rho_med, rho_high))
Vnasa  = m_kg / rho_nasa_val
LD_nasa = np.full(N, np.nan)

for i in range(N):
    if geom[i] == 'Plate' and w1[i] > 0 and w2[i] > 0:
        LD_nasa[i] = (4*Vnasa[i]/(np.pi*w1[i]*w2[i])) / np.sqrt(w1[i]*w2[i])
    elif geom[i] == 'Sphere' and w2[i] > 0:
        LD_nasa[i] = w2[i] / np.sqrt(4*Vnasa[i]/(np.pi*w2[i]))
    elif geom[i] == 'Cylinder' and w1[i] > 0:
        LD_nasa[i] = w1[i] / np.sqrt(4*Vnasa[i]/(np.pi*w1[i]))

fig, ax = plt.subplots(figsize=(9, 5))
for k, (mat_name, mask) in enumerate(zip(materials_list, masks_list)):
    mask_real = mask & np.isfinite(LD)     & (LD > 0)
    mask_nasa = mask & np.isfinite(LD_nasa) & (LD_nasa > 0)
    if np.sum(mask_real) < 5:
        continue
    c_real, _ = np.histogram(LD[mask_real],     bins=edges)
    c_nasa, _ = np.histogram(LD_nasa[mask_nasa], bins=edges)
    ax.plot(centers_all, c_real, '-',  color=colors_plot[k], linewidth=2,
            label=f'{mat_name} (experimental)')
    ax.plot(centers_all, c_nasa, '--', color=colors_plot[k], linewidth=2,
            label=f'{mat_name} (NASA)')
ax.set_xscale('log')
ax.set_xlabel(r'$L/D$', fontsize=18)
ax.set_ylabel('Fragment count', fontsize=18)
ax.set_title(rf'Shape distribution: {shot_label} vs NASA', fontsize=20)
ax.legend(loc='best', fontsize=12);  ax.grid(True)
plt.tight_layout();  plt.show()

# ================================================================
# 24) TABELLA PICCHI L/D: REALE vs NASA per materiale e geometria
# ================================================================
print(f'\n--- Tabella picco L/D (reale vs NASA) ---')
print(f'{"Materiale":<12} | {"Geom":<10} | {"Picco Reale":<12} | {"Picco NASA":<12}')
print('-' * 55)

for k, mat_name in enumerate(materials_list, start=1):
    for g in geom_types:
        mask_r = (mat_group == k) & (geom == g) & np.isfinite(LD)     & (LD > 0)
        mask_n = (mat_group == k) & (geom == g) & np.isfinite(LD_nasa) & (LD_nasa > 0)
        if np.sum(mask_r) < 5 or np.sum(mask_n) < 5:
            print(f'{mat_name:<12} | {g:<10} | {"-":<12} | {"-":<12}')
            continue
        cr, _ = np.histogram(LD[mask_r],      bins=edges_lin)
        cn, _ = np.histogram(LD_nasa[mask_n], bins=edges_lin)
        LDp_r = centers_lin[np.argmax(cr)]
        LDp_n = centers_lin[np.argmax(cn)]
        print(f'{mat_name:<12} | {g:<10} | '
              f'{format_ratio(LDp_r):<12} | {format_ratio(LDp_n):<12}')

print('-' * 55)
print(f'\n--- Script COMPLETATO ({shot_label} | {size_method}-based) ---')