# ============================================================
# Confronto distribuzione A/m per Pico1 e Pico2
# NASA SBM + EVOLVE 4.0
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.chdir('/Users/alessandrorossi/Desktop/PYTHON')

# ============================================================
# FUNZIONE DI CARICAMENTO DATI
# MATLAB: function [Lc_mm, m_g, mat] = loadData(fname)
# Python: def loadData(fname) — stesso concetto
# ============================================================
def loadData(fname):
    T = pd.read_excel(fname)
    Lc_mm = T['Lc'].values
    m_g   = T['m'].values
    # Controlla se esiste la colonna Materiale
    # MATLAB: any(strcmp(...)) → Python: 'Materiale' in T.columns
    if 'Materiale' in T.columns:
        mat = T['Materiale'].astype(str).values
    else:
        mat = np.array(['' for _ in range(len(Lc_mm))])
    valid = ~np.isnan(Lc_mm) & ~np.isnan(m_g)
    return Lc_mm[valid], m_g[valid], mat[valid]

# ============================================================
# CARICAMENTO DEI DUE DATASET
# ============================================================
Lc1_mm, m1_g, mat1 = loadData('pico1.xlsx')
Lc2_mm, m2_g, mat2 = loadData('Pico2.xlsx')

# Conversioni
Lc1_m = Lc1_mm * 1e-3;  m1_kg = m1_g * 1e-3
Lc2_m = Lc2_mm * 1e-3;  m2_kg = m2_g * 1e-3

# ============================================================
# AREA NASA SBM
# ============================================================
def area_nasa(Lc_m):
    A = np.zeros_like(Lc_m)
    mask_s = Lc_m < 0.00167
    A[mask_s]  = 0.540424 * Lc_m[mask_s] ** 2
    A[~mask_s] = 0.556945 * Lc_m[~mask_s] ** 2.047077
    return A

A1 = area_nasa(Lc1_m)
A2 = area_nasa(Lc2_m)

Am1 = A1 / m1_kg
Am2 = A2 / m2_kg

# ============================================================
# PARAMETRI EVOLVE 4.0
# ============================================================
EMR   = 80
sigma = 0.4

Lc1_cm = Lc1_m * 100;  Lc2_cm = Lc2_m * 100
mu1 = -1.91 - 0.5 * np.log10(Lc1_cm) + 0.3 * np.log10(EMR)
mu2 = -1.91 - 0.5 * np.log10(Lc2_cm) + 0.3 * np.log10(EMR)

logAm_theor1 = np.random.normal(mu1, sigma)
logAm_theor2 = np.random.normal(mu2, sigma)

# ============================================================
# ISTOGRAMMI NORMALIZZATI
# ============================================================
edges   = np.arange(-2, 2.1, 0.1)
centers = edges[:-1] + np.diff(edges) / 2

def norm_hist(data, edges):
    counts, _ = np.histogram(data, bins=edges)
    return counts / counts.sum()

freq1  = norm_hist(np.log10(Am1), edges)
freq2  = norm_hist(np.log10(Am2), edges)
freqT1 = norm_hist(logAm_theor1, edges)
freqT2 = norm_hist(logAm_theor2, edges)

# ============================================================
# PLOT CONFRONTO
# ============================================================
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(centers, freq1,  width=0.1, color=[0.3, 0.5, 0.9],
       edgecolor='none', label='Central exp')
ax.bar(centers, freq2,  width=0.06, color=[0.9, 0.4, 0.4],
       edgecolor='none', alpha=0.6, label='Glancing exp')
ax.plot(centers, freqT1, 'b--', linewidth=1.8, label='Central EVOLVE 4.0')
ax.plot(centers, freqT2, 'r--', linewidth=1.8, label='Glancing EVOLVE 4.0')
ax.set_xlabel(r'$\log_{10}\left(\frac{A}{m}\right)\;[\mathrm{m^2/kg}]$', fontsize=18)
ax.set_ylabel(r'$N/N_{\mathrm{TOT}}$', fontsize=18)
ax.set_title(r'$A/m$ Distribution: Central vs Glancing Impact', fontsize=20)
ax.legend(loc='upper right', fontsize=14)
ax.grid(True)
plt.tight_layout()
plt.show()

# Picchi globali
print('\n========= PICCHI GLOBALI A/m =========')
for label, freq in [('Pico1 sperim.', freq1), ('Pico1 EVOLVE', freqT1),
                     ('Pico2 sperim.', freq2), ('Pico2 EVOLVE', freqT2)]:
    idx = np.argmax(freq)
    print(f'{label:<14}: log10(A/m)={centers[idx]:.2f}  → A/m = {10**centers[idx]:.3f} m²/kg')
print('======================================\n')

# ============================================================
# ISTOGRAMMI PER MATERIALE (confronto Pico1 vs Pico2)
# ============================================================
def make_masks(mat):
    mat_low = np.array([m.lower() for m in mat])
    return {
        'Electronics': np.array(['elett' in m for m in mat_low]),
        'Metals':      np.array(['alluminio' in m or 'acciaio' in m for m in mat_low]),
        'Plastics':    np.array(['pla' in m or 'plastic' in m for m in mat_low]),
        'Tape':        np.array(['nastro' in m for m in mat_low]),
    }

masks1 = make_masks(mat1)
masks2 = make_masks(mat2)

colors = {
    'Electronics': [0.3, 0.7, 0.3],
    'Metals':      [0.5, 0.5, 0.5],
    'Plastics':    [0.9, 0.4, 0.4],
    'Tape':        [0.8, 0.6, 0.2],
}

print('===== PICCHI PER MATERIALE (SPERIMENTALI) =====')
for name in ['Electronics', 'Metals', 'Plastics', 'Tape']:
    m1 = masks1[name];  m2 = masks2[name]
    if not np.any(m1) and not np.any(m2):
        continue

    col = colors[name]
    fig, ax = plt.subplots(figsize=(8, 5))

    if np.any(m1):
        f1 = norm_hist(np.log10(Am1[m1]), edges)
        ax.bar(centers, f1, width=0.1, color=col,
               edgecolor='none', alpha=0.7, label='Central')
        idx1 = np.argmax(f1)
        print(f'Pico1 {name:<12}: log10(A/m)={centers[idx1]:.2f} → A/m={10**centers[idx1]:.3f} m²/kg')

    if np.any(m2):
        f2 = norm_hist(np.log10(Am2[m2]), edges)
        ax.bar(centers, f2, width=0.1, color=col,
               edgecolor='black', alpha=0.4, label='Glancing')
        idx2 = np.argmax(f2)
        print(f'Pico2 {name:<12}: log10(A/m)={centers[idx2]:.2f} → A/m={10**centers[idx2]:.3f} m²/kg')

    ax.set_xlabel(r'$\log_{10}\left(\frac{A}{m}\right)\;[\mathrm{m^2/kg}]$', fontsize=18)
    ax.set_ylabel(r'$N/N_{\mathrm{TOT}}$', fontsize=18)
    ax.set_title(f'$A/m$ Distribution: {name}', fontsize=20)
    ax.legend(loc='upper right', fontsize=14)
    ax.grid(True)
    plt.tight_layout()
    plt.show()

print('================================================')
