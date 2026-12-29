# ============================================================
# Analisi frammenti da impatto picosatellite
# File Excel: "pico1.xlsx"
# Obiettivo:
# - Grafico cumulativo (N vs Lc)
# - Grafico massa vs Lc in scala log-log
#   con fit sperimentale e curva teorica NASA SBM (m ∝ Lc^2.3)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# IMPORTAZIONE DATI DA EXCEL
# MATLAB: T = readtable(filename)
# Python: pd.read_excel() — stesso concetto, si chiama DataFrame
# ============================================================
filename = '/Users/alessandrorossi/Desktop/PYTHON/pico2.xlsx'
T = pd.read_excel(filename)

# Estraggo colonne utili
# MATLAB: T.("Lc")
# Python:  T["Lc"] — stessa cosa, sintassi leggermente diversa
Lc = T["Lc"].values   # .values converte in array numpy (come i vettori MATLAB)
m  = T["m"].values

# Pulizia dati (elimino valori mancanti NaN)
# MATLAB: ~isnan(Lc) & ~isnan(m)
# Python:  ~np.isnan() — identico, cambia solo il prefisso np.
valid_idx = ~np.isnan(Lc) & ~np.isnan(m)
Lc = Lc[valid_idx]
m  = m[valid_idx]

# ============================================================
# ORDINAMENTO PER GRAFICO CUMULATIVO
# MATLAB: sort(Lc)
# Python:  np.sort(Lc) — identico
# ============================================================
Lc_sorted = np.sort(Lc)
Nrev = np.arange(len(Lc_sorted), 0, -1)  # frammenti >= Lc, conta a rovescio

# ============================================================
# GRAFICO 1: distribuzione cumulativa
# MATLAB: figure + semilogx
# Python:  plt.figure() + plt.plot() con scala log impostata dopo
# ============================================================
plt.figure(figsize=(8, 6))
plt.plot(Lc_sorted, Nrev, 'r*', linewidth=1.5, markersize=4)
plt.grid(True)

# Linea verticale a Lc = 2 mm
# MATLAB: xline(2, ...)
# Python:  plt.axvline(x=2, ...) — stesso effetto
plt.axvline(x=2, color='black', linestyle='--', linewidth=1.8, label=r'$L_c = 2\,\mathrm{mm}$')

# Etichette con LaTeX — funziona uguale a MATLAB con r"..." davanti alla stringa
plt.xlabel(r'$L_c$ [mm]', fontsize=18)
plt.ylabel(r'$N$', fontsize=18)
plt.title(r'Cumulative distribution: Glancing shot', fontsize=20)

# Scala log-log
# MATLAB: set(gca, 'XScale', 'log', 'YScale', 'log')
# Python:  due righe separate
plt.xscale('log')
plt.yscale('log')
plt.tight_layout()
plt.show()

# ============================================================
# GRAFICO 2: Massa vs Lc con fit log-log e curva NASA SBM
# ============================================================
plt.figure(figsize=(8, 6))

# Scatter plot
# MATLAB: scatter(Lc, m, 25, 'filled', ...)
# Python:  plt.scatter() — stesso concetto
plt.scatter(Lc, m, s=25, color=[0.9, 0.447, 0.241], label='Experimental data: Glancing shot')
plt.xscale('log')
plt.yscale('log')
plt.grid(True)
plt.xlabel(r'$L_c$ [mm]', fontsize=18)
plt.ylabel(r'$m$ [g]', fontsize=18)
plt.title(r'$m$ vs $L_c$: Glancing shot', fontsize=20)

# === Fit log-log sui dati sperimentali ===
# MATLAB: polyfit(log10(Lc), log10(m), 1)
# Python:  np.polyfit() — identico!
coeffs = np.polyfit(np.log10(Lc), np.log10(m), 1)
a_fit = coeffs[0]   # pendenza    — MATLAB usa (1), Python usa [0]
b_fit = coeffs[1]   # intercetta  — MATLAB usa (2), Python usa [1]

Lc_fit = np.logspace(np.log10(min(Lc)), np.log10(max(Lc)), 200)
m_fit  = 10 ** (a_fit * np.log10(Lc_fit) + b_fit)
plt.plot(Lc_fit, m_fit, 'r-', linewidth=2,
         label=rf'Experimental fit: $m \propto L_c^{{{a_fit:.2f}}}$')

# === Curva NASA SBM ===
m_SBM = (5.74e-4) * (Lc_fit ** 2.3)
plt.plot(Lc_fit, m_SBM, 'k--', linewidth=2,
         label=r'Olivieri et al.: $m \propto L_c^{2.3}$')

plt.legend(fontsize=14, loc='lower right')
plt.tight_layout()
plt.show()

# === Stampa risultati fit ===
# MATLAB: fprintf(...)
# Python:  print() oppure f-string — più semplice e leggibile
k_fit = 10 ** b_fit
print('\n=================== RISULTATI FIT LOG-LOG PICO1 ===================')
print(f'Equazione del fit:  log10(m) = {a_fit:.3f} * log10(Lc) + {b_fit:.3f}')
print(f'In forma esponenziale:  m = {k_fit:.3g} * Lc^{a_fit:.2f}')
print('=============================================================\n')
