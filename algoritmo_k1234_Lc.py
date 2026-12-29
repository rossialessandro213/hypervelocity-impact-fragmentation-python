# ================================================================
# Ottimizzazione di k1–k4 separata per classi basate su Lc
# ================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.chdir('/Users/alessandrorossi/Desktop/PYTHON')

# ================================================================
# PARAMETRI UTENTE
# ================================================================
filename     = 'Pico2.xlsx'
target_match = 90    # obiettivo percentuale matching
show_best    = True  # mostra aggiornamenti intermedi
# In Python True/False con la maiuscola — in MATLAB era true/false minuscolo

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
# 2) DEFINIZIONE CLASSI SU BASE Lc (percentili)
# MATLAB: prctile(Lc, 35) → Python: np.percentile(Lc, 35)
# ================================================================
pct20 = np.percentile(Lc, 35)
pct80 = np.percentile(Lc, 80)

print(f'Soglie Lc: Small < {pct20:.2f}, Large > {pct80:.2f} (mm)')

# np.where annidato come negli script precedenti
class_Lc = np.where(Lc > pct80, 'Large',
           np.where(Lc < pct20, 'Small', 'Medium'))

print(f'\nDistribuzione per classi Lc:')
for cls in ['Large', 'Medium', 'Small']:
    n_cls = np.sum(class_Lc == cls)
    print(f'  {cls:<6} : {n_cls} ({100*n_cls/N:.1f}%)')

# ================================================================
# 3) RANGE PARAMETRI
# ================================================================
k1_range = np.arange(0.05, 0.65, 0.05)
k2_range = np.arange(0.5,  2.1,  0.1)
k3_range = np.arange(0.1,  1.1,  0.1)
k4_range = np.arange(0.1,  1.1,  0.1)

# ================================================================
# FUNZIONE DI CLASSIFICAZIONE con 4 parametri
# Uguale agli script precedenti ma con k3 e k4 in più
# ================================================================
def classifica_4k(w1, w2, w3, Lc, k1, k2, k3, k4):
    N = len(w1)
    geom = np.empty(N, dtype=object)
    for i in range(N):
        if (k1 * w1[i] < w2[i]) and (k3 * w2[i] > w3[i]):
            geom[i] = 'piastra'
        elif (k4 * w1[i] > w2[i]) and (k2 * Lc[i] < w1[i]):
            geom[i] = 'cilindro'
        else:
            geom[i] = 'sfera'
    return geom

# ================================================================
# 4) OTTIMIZZAZIONE PER CIASCUNA CLASSE Lc
# MATLAB: struct() per salvare i risultati
# Python:  dizionario {} — stessa idea, sintassi diversa
#
# Un dizionario funziona così:
#   best_results['Large']['match'] = 85.3
# È come best_results.Large.match in MATLAB
# ================================================================
classes      = ['Large', 'Medium', 'Small']
best_results = {}  # dizionario vuoto — ci aggiungiamo i risultati dentro il loop

for cls in classes:
    sel  = class_Lc == cls
    n_cls = np.sum(sel)

    if n_cls < 5:
        print(f'\nClasse {cls}: troppo pochi frammenti, salto.')
        continue

    print(f'\n=== Ottimizzazione per classe: {cls} ===')

    w1_t   = w1[sel]
    w2_t   = w2[sel]
    w3_t   = w3[sel]
    Lc_t   = Lc[sel]
    tipo_t = tipo_visivo[sel]
    Nt     = len(w1_t)

    best_match_t = 0
    best_k       = [np.nan, np.nan, np.nan, np.nan]
    best_geom_t  = np.empty(Nt, dtype=object)
    best_vec_t   = np.zeros(Nt, dtype=bool)

    # Loop su 4 parametri — identico a MATLAB, solo sintassi Python
    found = False
    for k1 in k1_range:
        if found: break
        for k2 in k2_range:
            if found: break
            for k3 in k3_range:
                if found: break
                for k4 in k4_range:

                    geom_try = classifica_4k(w1_t, w2_t, w3_t, Lc_t, k1, k2, k3, k4)

                    match = (geom_try == tipo_t) | \
                            ((geom_try == 'sfera') & (tipo_t == 'nugget')) | \
                            ((geom_try == 'nugget') & (tipo_t == 'sfera'))

                    perc_true = 100 * np.sum(match) / Nt

                    if perc_true > best_match_t:
                        best_match_t = perc_true
                        best_k       = [k1, k2, k3, k4]
                        best_geom_t  = geom_try.copy()
                        best_vec_t   = match.copy()
                        if show_best:
                            print(f'  New best {perc_true:.2f}% '
                                  f'(k1={k1:.2f} k2={k2:.2f} '
                                  f'k3={k3:.2f} k4={k4:.2f})')

                    if best_match_t >= target_match:
                        found = True
                        break

    # Salvo risultati nel dizionario
    # MATLAB: best_results.(cls).k = best_k
    # Python:  best_results[cls] = {'k': best_k, ...}
    best_results[cls] = {
        'k':     best_k,
        'match': best_match_t,
        'geom':  best_geom_t,
        'mask':  sel,
        'vec':   best_vec_t
    }

    print(f'\nClasse {cls}: miglior match = {best_match_t:.2f}% '
          f'(k = [{best_k[0]:.2f} {best_k[1]:.2f} '
          f'{best_k[2]:.2f} {best_k[3]:.2f}])')

# ================================================================
# 5) RIEPILOGO FINALE
# ================================================================
print(f'\n=== RIEPILOGO FINALE ===')
for cls in classes:
    if cls not in best_results:
        continue
    br = best_results[cls]
    k  = br['k']
    print(f'  {cls:<6} : match = {br["match"]:.2f}%   '
          f'(k1={k[0]:.2f} k2={k[1]:.2f} k3={k[2]:.2f} k4={k[3]:.2f})')

# ================================================================
# 6) ERRORE PER CLASSE E MATCHING COMPLESSIVO
# ================================================================
print(f'\n--- Percentuale di errore per Lc-classi ---')

total_true = 0
total_all  = 0

for cls in classes:
    if cls not in best_results:
        continue
    br      = best_results[cls]
    mask    = br['mask']
    n_cls   = np.sum(mask)
    n_true  = np.sum(br['vec'])
    total_true += n_true
    total_all  += n_cls
    err = 100 * (1 - n_true / n_cls)
    print(f'  {cls:<6} : errore = {err:.1f}% (su {n_cls} frammenti)')

if total_all > 0:
    total_match = 100 * total_true / total_all
    print(f'\n=== Matching complessivo su tutti i frammenti: {total_match:.2f}% ===')

print('\nOttimizzazione completata su classi basate su Lc.')
