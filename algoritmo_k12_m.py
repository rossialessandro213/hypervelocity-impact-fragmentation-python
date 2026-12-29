# ================================================================
# Classificazione con ottimizzazione automatica di k1 e k2
# Suddivisa per taglia (Large, Medium, Small)
# ================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.chdir('/Users/alessandrorossi/Desktop/PYTHON')

# ================================================================
# PARAMETRI UTENTE
# ================================================================
filename = 'Pico2.xlsx'
target_match = 90  # [%] obiettivo di convergenza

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
# 2) CLASSIFICAZIONE PER TAGLIA
# Come prima, usiamo np.where() invece del loop
# ================================================================
taglia = np.where(m_g > 0.1000, 'Large',
         np.where(m_g >= 0.0100, 'Medium', 'Small'))

nL = np.sum(taglia == 'Large')
nM = np.sum(taglia == 'Medium')
nS = np.sum(taglia == 'Small')

print(f'\nDistribuzione taglie:')
print(f'  Large  : {nL} ({100*nL/N:.1f}%)')
print(f'  Medium : {nM} ({100*nM/N:.1f}%)')
print(f'  Small  : {nS} ({100*nS/N:.1f}%)')

# ================================================================
# 3) RANGE PARAMETRI
# MATLAB: 0.05:0.05:0.5 → Python: np.arange() come prima
# ================================================================
k1_range = np.arange(0.05, 0.55, 0.05)
k2_range = np.arange(0.5,  2.1,  0.1)

# ================================================================
# FUNZIONE DI CLASSIFICAZIONE
# In MATLAB era una "funzione locale" in fondo al file.
# In Python si definisce con "def" prima di usarla — stessa idea.
# ================================================================
def classifica(w1, w2, w3, Lc, k1, k2):
    """Classifica ogni frammento in piastra, cilindro o sfera."""
    N = len(w1)
    geom = np.empty(N, dtype=object)  # dtype=object come negli script precedenti
    for i in range(N):
        if (k1 * w1[i] < w2[i]) and (0.25 * w2[i] > w3[i]):
            geom[i] = 'piastra'
        elif (0.25 * w1[i] > w2[i]) and (k2 * Lc[i] < w1[i]):
            geom[i] = 'cilindro'
        else:
            geom[i] = 'sfera'
    return geom

# ================================================================
# 4) OTTIMIZZAZIONE SEPARATA PER OGNI TAGLIA
# MATLAB: for t = 1:numel(taglie) → Python: for t, tag in enumerate(taglie)
# enumerate() ci dà sia l'indice t che il valore tag — più comodo
# ================================================================
taglie        = ['Large', 'Medium', 'Small']
best_k1       = np.zeros(3)
best_k2       = np.zeros(3)
best_match    = np.zeros(3)
geom_best     = np.empty(N, dtype=object)

for t, tag in enumerate(taglie):
    mask_t = taglia == tag
    n_t = np.sum(mask_t)

    if n_t < 5:
        print(f'\n--- Skip taglia {tag} (pochi frammenti) ---')
        continue

    print(f'\n--- Ottimizzazione per taglia {tag} ---')

    # Estraggo solo i frammenti di questa taglia
    w1_t   = w1[mask_t]
    w2_t   = w2[mask_t]
    w3_t   = w3[mask_t]
    Lc_t   = Lc[mask_t]
    tipo_t = tipo_visivo[mask_t]

    best_match_t = 0
    best_k1_t    = np.nan
    best_k2_t    = np.nan
    best_geom_t  = np.empty(n_t, dtype=object)

    for k1 in k1_range:
        for k2 in k2_range:

            # Classifico usando la funzione definita sopra
            geom_try = classifica(w1_t, w2_t, w3_t, Lc_t, k1, k2)

            # Matching — identico agli script precedenti
            match = (geom_try == tipo_t) | \
                    ((geom_try == 'sfera') & (tipo_t == 'nugget')) | \
                    ((geom_try == 'nugget') & (tipo_t == 'sfera'))

            perc_true = 100 * np.sum(match) / len(match)

            if perc_true > best_match_t:
                best_match_t = perc_true
                best_k1_t    = k1
                best_k2_t    = k2
                best_geom_t  = geom_try.copy()

            if perc_true >= target_match:
                break

        if best_match_t >= target_match:
            break

    best_k1[t]       = best_k1_t
    best_k2[t]       = best_k2_t
    best_match[t]    = best_match_t
    geom_best[mask_t] = best_geom_t

    print(f'  → k1={best_k1_t:.2f} k2={best_k2_t:.2f}  | Matching={best_match_t:.1f}%')

# ================================================================
# 5) RISULTATI FINALI
# ================================================================
print(f'\n=== RISULTATI FINALI ===')
for t, tag in enumerate(taglie):
    print(f'  {tag:<6} : k1={best_k1[t]:.2f} k2={best_k2[t]:.2f} | Matching={best_match[t]:.1f}%')
print('------------------------------------------')

# ================================================================
# 6) MATCHING COMPLESSIVO
# ================================================================
match_all = (geom_best == tipo_visivo) | \
            ((geom_best == 'sfera') & (tipo_visivo == 'nugget')) | \
            ((geom_best == 'nugget') & (tipo_visivo == 'sfera'))

match_perc = 100 * np.sum(match_all) / N
print(f'Matching complessivo: {match_perc:.1f}% (True = {np.sum(match_all)} / {N})')

# ================================================================
# 7) ERRORE PER TAGLIA
# ================================================================
print(f'\n--- Percentuale di errore per taglia ---')
for tag in taglie:
    mask_t = taglia == tag
    n_t = np.sum(mask_t)
    if n_t == 0:
        continue
    err_t = 100 * (1 - np.sum(match_all[mask_t]) / n_t)
    print(f'  {tag:<6} : errore = {err_t:.1f}% (su {n_t} frammenti)')
print('------------------------------------------')

# ================================================================
# 8) TABELLA RIASSUNTIVA (prime 20 righe)
# ================================================================
nshow = min(20, N)
tabella = pd.DataFrame({
    'Geom_calcolata': geom_best[:nshow],
    'Geom_visiva':    tipo_visivo[:nshow],
    'Taglia':         taglia[:nshow],
    'Coincide':       match_all[:nshow]
})
print(f'\nPrime {nshow} righe:')
print(tabella.to_string(index=False))

# ================================================================
# 9) GRAFICO MATCHING PER TAGLIA
# ================================================================
plt.figure(figsize=(6, 5))
plt.bar(taglie, best_match, color=[0.2, 0.4, 0.8])
plt.ylabel('Percentuale di matching [%]')
plt.title('Ottimizzazione separata per taglia')
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()
