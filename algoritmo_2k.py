# ================================================================
# Classificazione con ottimizzazione automatica di k1 e k2
# Obiettivo: ottenere >=90% di match con classificazione visiva
# ================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.chdir('/Users/alessandrorossi/Desktop/PYTHON')

# ================================================================
# 1) LETTURA DATI
# MATLAB: readtable() → Python: pd.read_excel()
# ================================================================
filename = 'Pico2.xlsx'
T = pd.read_excel(filename)

# Estraggo colonne — identico a MATLAB, cambia solo la sintassi
w1  = T['w1'].values
w2  = T['w2'].values
w3  = T['w3'].values
Lc  = T['Lc'].values
m_g = T['m'].values
tipo_visivo = T['Tipo'].astype(str).str.strip().str.lower().values
print("Valori unici nella colonna Tipo:")
print(np.unique(tipo_visivo))
# .astype(str)      → converte in stringa (come string() in MATLAB)
# .str.strip()      → rimuove spazi (come strtrim() in MATLAB)
# .str.lower()      → minuscolo (come lower() in MATLAB)
# Facciamo tutto subito così non dobbiamo ripeterlo dopo

N = len(T)
print(f'Numero frammenti letti: {N}')

# ================================================================
# 2) RICERCA OTTIMALE k1, k2
# MATLAB: for k1 = 0.05:0.05:0.5
# Python:  np.arange(0.05, 0.55, 0.05) — stesso range, sintassi diversa
# ================================================================
k1_range = np.arange(0.05, 0.55, 0.05)
k2_range = np.arange(0.5,  2.1,  0.1)
target_match = 90  # obiettivo percentuale

best_match = 0
best_k1    = np.nan
best_k2    = np.nan
# DOPO
best_geom = np.empty(N, dtype=object)

for k1 in k1_range:
    for k2 in k2_range:

        # Classificazione per ogni frammento
        # MATLAB: for i = 1:N → Python: for i in range(N)
        # DOPO (funziona)
        geom = np.empty(N, dtype=object)
        for i in range(N):
            if (k1 * w1[i] < w2[i]) and (0.25 * w2[i] > w3[i]):
                geom[i] = 'piastra'
            elif (0.25 * w1[i] > w2[i]) and (k2 * Lc[i] < w1[i]):
                geom[i] = 'cilindro'
            else:
                geom[i] = 'sfera'

        # Confronto con classificazione visiva
        # MATLAB: strcmp() con condizione speciale sfera/nugget
        # Python:  confronto array con | per "oppure"
        match = (geom == tipo_visivo) | \
                ((geom == 'sfera') & (tipo_visivo == 'nugget')) | \
                ((geom == 'nugget') & (tipo_visivo == 'sfera'))

        perc_true = 100 * np.sum(match) / N

        # Aggiorna best se questo risultato è migliore
        if perc_true > best_match:
            best_match = perc_true
            best_k1    = k1
            best_k2    = k2
            best_geom  = geom.copy()

        # Fermati se superi il target
        if perc_true >= target_match:
            break

    if best_match >= target_match:
        break

# ================================================================
# 3) RISULTATI
# MATLAB: fprintf() → Python: print() con f-string
# ================================================================
print(f'\nMiglior risultato:')
print(f'  Match = {best_match:.1f}% ({int(best_match*N/100)} / {N})')
print(f'  Parametri ottimali: k1 = {best_k1:.2f} , k2 = {best_k2:.2f}')

# ================================================================
# 4) TABELLA CONFRONTO (primi 15 frammenti)
# MATLAB: table() + disp() → Python: pd.DataFrame() + print()
# ================================================================
nshow = min(N, 15)

coincide = (best_geom[:nshow] == tipo_visivo[:nshow]) | \
           ((best_geom[:nshow] == 'sfera') & (tipo_visivo[:nshow] == 'nugget')) | \
           ((best_geom[:nshow] == 'nugget') & (tipo_visivo[:nshow] == 'sfera'))

tabella = pd.DataFrame({
    'Calcolato': best_geom[:nshow],
    'Visivo':    tipo_visivo[:nshow],
    'Coincide':  coincide
})
print('\nPrimi 15 frammenti:')
print(tabella.to_string(index=False))

# ================================================================
# 5) GRAFICO A BARRE
# MATLAB: bar() → Python: plt.bar() — stesso concetto
# ================================================================
plt.figure(figsize=(6, 5))
plt.bar(['True', 'False'],
        [best_match, 100 - best_match],
        color=['steelblue', 'salmon'])
plt.ylabel('Percentuale [%]')
plt.title(f'Confronto classificazione (k1={best_k1:.2f}, k2={best_k2:.2f})')
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()
