# ================================================================
# Classificazione con analisi errori per taglia (Large / Medium / Small)
# Basato su geometria w1,w2,w3,Lc e confronto con classificazione visiva
# ================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.chdir('/Users/alessandrorossi/Desktop/PYTHON')

# ================================================================
# PARAMETRI UTENTE — cambiali qui se vuoi testare valori diversi
# ================================================================
filename = 'Pico2.xlsx'
k1 = 0.45    # parametro per piastra
k2 = 1.6     # parametro per cilindro

# ================================================================
# 1) LETTURA DATI
# ================================================================
T = pd.read_excel(filename)

w1  = T['w1'].values
w2  = T['w2'].values
w3  = T['w3'].values
Lc  = T['Lc'].values
m_g = T['m'].values
tipo_visivo = T['Tipo'].astype(str).str.strip().str.lower().values

N = len(T)
print(f'Numero frammenti letti: {N}')

# ================================================================
# 2) CLASSIFICAZIONE GEOMETRICA con k1, k2 scelti
# ================================================================
geom_calc = np.empty(N, dtype=object)

for i in range(N):
    if (k1 * w1[i] < w2[i]) and (0.25 * w2[i] > w3[i]):
        geom_calc[i] = 'piastra'
    elif (0.25 * w1[i] > w2[i]) and (k2 * Lc[i] < w1[i]):
        geom_calc[i] = 'cilindro'
    else:
        geom_calc[i] = 'sfera'

# ================================================================
# 3) MATCHING CON CLASSIFICAZIONE VISIVA
# ================================================================
match = (geom_calc == tipo_visivo) | \
        ((geom_calc == 'sfera') & (tipo_visivo == 'nugget')) | \
        ((geom_calc == 'nugget') & (tipo_visivo == 'sfera'))

perc_match_total = 100 * np.sum(match) / N
print(f'\nRisultato complessivo:')
print(f'  Matching totale: {perc_match_total:.1f}%  (True = {np.sum(match)} / {N})')
print(f'  Parametri: k1 = {k1:.2f} , k2 = {k2:.2f}')

# ================================================================
# 4) CLASSIFICAZIONE PER TAGLIA
# MATLAB: if/elseif dentro un loop
# Python: np.where() — più compatto, evita il loop completamente
# ================================================================
taglia = np.where(m_g > 0.1000, 'Large',
         np.where(m_g >= 0.0100, 'Medium', 'Small'))
# np.where(condizione, valore_se_vero, valore_se_falso)
# annidando due np.where otteniamo lo stesso effetto dell'if/elseif/else

print(f'\nDistribuzione taglie:')
for t in ['Large', 'Medium', 'Small']:
    n_t = np.sum(taglia == t)
    print(f'  {t:<6} : {n_t} frammenti ({100*n_t/N:.1f}%)')
# {t:<6} allinea il testo a sinistra in 6 caratteri — come %-6s in MATLAB

# ================================================================
# 5) PERCENTUALE DI ERRORE PER TAGLIA
# ================================================================
print(f'\n--- Percentuale di errore per taglia ---')
for t in ['Large', 'Medium', 'Small']:
    sel = taglia == t
    n_sel = np.sum(sel)
    if n_sel == 0:
        print(f'  {t:<6} : nessun frammento')
        continue
    correct = np.sum(match[sel])
    err_perc = 100 * (1 - correct / n_sel)
    print(f'  {t:<6} : errore = {err_perc:.1f}% (su {n_sel} frammenti)')

# ================================================================
# 6) TABELLA CONFRONTO (primi 15 frammenti)
# ================================================================
nshow = min(N, 15)
tabella = pd.DataFrame({
    'Geom_calcolata': geom_calc[:nshow],
    'Geom_visiva':    tipo_visivo[:nshow],
    'Taglia':         taglia[:nshow],
    'Coincide':       match[:nshow]
})
print(f'\nPrimi {nshow} frammenti:')
print(tabella.to_string(index=False))

# ================================================================
# 7) GRAFICO ERRORE PER TAGLIA
# MATLAB: bar(cats, err_vals)
# Python:  plt.bar() con lista di etichette
# ================================================================
taglie_labels = ['Large', 'Medium', 'Small']
err_vals = []
for t in taglie_labels:
    sel = taglia == t
    n_sel = np.sum(sel)
    if n_sel == 0:
        err_vals.append(np.nan)
    else:
        correct = np.sum(match[sel])
        err_vals.append(100 * (1 - correct / n_sel))

plt.figure(figsize=(6, 5))
plt.bar(taglie_labels, err_vals, color=[0.2, 0.4, 0.8])
plt.ylabel('Errore di matching [%]')
plt.title(f'Errore per taglia (k1={k1:.2f}, k2={k2:.2f})')
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()

print('\nAnalisi completata.')
