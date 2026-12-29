# ============================================================
# Area-to-Mass Ratio (A/m) Distribution - NASA SBM formulation
# Central shot - pico1.xlsx
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

os.chdir('/Users/alessandrorossi/Desktop/PYTHON')

# ============================================================
# IMPORTAZIONE E PULIZIA DATI
# ============================================================
filename = 'pico2.xlsx'
T = pd.read_excel(filename)

Lc_mm = T['Lc'].values
m_g   = T['m'].values
mat   = T['Materiale'].astype(str).values

# Pulizia — identica agli script precedenti
# DOPO (funziona)
valid = ~np.isnan(Lc_mm) & ~np.isnan(m_g) & (np.array([len(m) > 0 for m in mat]))
Lc_mm = Lc_mm[valid]
m_g   = m_g[valid]
mat   = mat[valid]

# Conversioni unità
Lc_m = Lc_mm * 1e-3   # mm -> m
m_kg = m_g  * 1e-3    # g  -> kg

# ============================================================
# AREA NASA SBM (Eq. 3-4)
# MATLAB: zeros(size(Lc_m)) → Python: np.zeros_like(Lc_m)
# ============================================================
A_m2 = np.zeros_like(Lc_m)
mask_small = Lc_m < 0.00167
mask_large = ~mask_small

A_m2[mask_small] = 0.540424 * (Lc_m[mask_small] ** 2)
A_m2[mask_large] = 0.556945 * (Lc_m[mask_large] ** 2.047077)

# A/m sperimentale
Am_exp = A_m2 / m_kg

# ============================================================
# ISTOGRAMMA GLOBALE + CONFRONTO EVOLVE 4.0
# ============================================================
edges   = np.arange(-2, 2.1, 0.1)
centers = edges[:-1] + np.diff(edges) / 2
# np.diff(edges)/2 è equivalente a diff(edges)/2 in MATLAB

# Dati sperimentali
counts_exp, _ = np.histogram(np.log10(Am_exp), bins=edges)
freq_exp = counts_exp / counts_exp.sum()

# Teoria EVOLVE 4.0
EMR    = 80
Lc_cm  = Lc_m * 100
mu     = -1.91 - 0.5 * np.log10(Lc_cm) + 0.3 * np.log10(EMR)
sigma  = 0.4

# normrnd in MATLAB → np.random.normal in Python
logAm_theor = np.random.normal(mu, sigma)
counts_theor, _ = np.histogram(logAm_theor, bins=edges)
freq_theor = counts_theor / counts_theor.sum()

# Plot globale
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(centers, freq_exp, width=0.1, color=[0.9, 0.4, 0.4],
       edgecolor='none', label='Experimental data')
ax.plot(centers, freq_theor, 'r--', linewidth=2, label='NASA EVOLVE 4.0')
ax.set_xlabel(r'$\log_{10}\left(\frac{A}{m}\right)\;[\mathrm{m^2/kg}]$', fontsize=18)
ax.set_ylabel(r'$N/N_{\mathrm{TOT}}$', fontsize=18)
ax.set_title('Area-to-Mass Ratio Distribution, glancing shot', fontsize=20)
ax.legend(loc='upper right', fontsize=14)
ax.grid(True)
plt.tight_layout()
plt.show()

# Picchi
idx_exp   = np.argmax(freq_exp)
idx_theor = np.argmax(freq_theor)
print('\n==== PEAKS OF A/m DISTRIBUTION ====')
print(f'Experimental peak: log10(A/m) = {centers[idx_exp]:.2f}  -->  A/m = {10**centers[idx_exp]:.3f} m^2/kg')
print(f'EVOLVE 4.0 peak:  log10(A/m) = {centers[idx_theor]:.2f}  -->  A/m = {10**centers[idx_theor]:.3f} m^2/kg')
print('===================================')

# ============================================================
# MASCHERE PER MATERIALE
# MATLAB: contains(lower(mat),"pla") → Python: np.char.lower + np.char.find
# Usiamo una list comprehension — più leggibile
# ============================================================
mat_low = np.array([m.lower() for m in mat])

mask_plast  = np.array(['pla' in m or 'plastic' in m for m in mat_low])
mask_met    = np.array(['alluminio' in m or 'acciaio' in m for m in mat_low])
mask_elet   = np.array(['elett' in m for m in mat_low])
mask_nastro = np.array(['nastro' in m for m in mat_low])

categories = [
    ('Electronics', mask_elet,   [0.3, 0.7, 0.3]),
    ('Metals',      mask_met,    [0.5, 0.5, 0.5]),
    ('Plastic',     mask_plast,  [0.9, 0.4, 0.4]),
    ('Tape',        mask_nastro, [1.0, 0.85, 0.2]),
]

# ============================================================
# ISTOGRAMMI PER SINGOLO MATERIALE
# MATLAB: for i = 1:size(categories,1) → Python: for name, mask, col in categories
# ============================================================
for name, mask, col in categories:
    if not np.any(mask):
        continue

    Am_mat = Am_exp[mask]

    fig, ax = plt.subplots(figsize=(8, 5))
    counts_mat, _ = np.histogram(np.log10(Am_mat), bins=edges)
    freq_mat = counts_mat / counts_mat.sum()
    ax.bar(centers, freq_mat, width=0.1, color=col, edgecolor='none')
    ax.set_xlabel(r'$\log_{10}\left(\frac{A}{m}\right)\;[\mathrm{m^2/kg}]$', fontsize=18)
    ax.set_ylabel(r'$N/N_{\mathrm{TOT}}$', fontsize=18)
    ax.set_title('Area-to-Mass Ratio Distribution, glancing shot', fontsize=20)
    ax.text(1.0, 0.09, f'$N_{{TOT}}={np.sum(mask)}$', fontsize=14)
    ax.grid(True)
    plt.tight_layout()
    plt.show()

    idx_peak = np.argmax(freq_mat)
    print(f'Material: {name:<12} | Peak log10(A/m)={centers[idx_peak]:.2f}  -->  A/m={10**centers[idx_peak]:.3f} m^2/kg')

# ============================================================
# SUBPLOT COMBINATO PER TUTTI I MATERIALI
# MATLAB: tiledlayout(2,2) → Python: plt.subplots(2,2)
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
fig.suptitle('Area-to-Mass Ratio by Material, glancing shot', fontsize=20)
axes = axes.flatten()  # trasforma la griglia 2x2 in lista piatta — più comodo nel loop

for idx, (name, mask, col) in enumerate(categories):
    ax = axes[idx]
    if not np.any(mask):
        ax.axis('off')
        continue
    Am_mat = Am_exp[mask]
    counts_mat, _ = np.histogram(np.log10(Am_mat), bins=edges)
    freq_mat = counts_mat / counts_mat.sum()
    ax.bar(centers, freq_mat, width=0.1, color=col, edgecolor='none')
    ax.set_title(name, fontsize=14)
    ax.set_xlabel(r'$\log_{10}(A/m)$', fontsize=14)
    ax.set_ylabel(r'$N/N_{TOT}$', fontsize=14)
    ax.grid(True)

plt.tight_layout()
plt.show()