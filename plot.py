
import os
import cfgrib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/test/temperature_bollettino',
    '/run/media/daniele.carnevale/Daniele2TB/test/temperature_bollettino',
]

lista_possibili_ARC_STORICO = [
    '/media/daniele/Daniele2TB/test/piccolo_ARC_STORICO',
    '/mnt/ARC_STORICO',
]

cartella_lavoro = [
    x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0]
os.chdir(cartella_lavoro)
del (lista_possibili_cartelle_lavoro)

cartella_ARC_STORICO = [
    x for x in lista_possibili_ARC_STORICO if os.path.exists(x)][0]
del (lista_possibili_ARC_STORICO)

from funzioni import f_settaggio_db
from funzioni import f_font_Helvetica
from funzioni import f_estrazione_ecmwf
from funzioni import f_estrazione_icon2i
from funzioni import f_estrazione_bolam_moloch

f_font_Helvetica()
connessione = f_settaggio_db()

# %%

stazioni_bollettino = [
    'IMPER', 'PTECO',
    'INASV', 'CAIRM',
    'CFUNZ', 'BUSAL',
    'CHIRI',
    'SPZIA', 'VALIG'
    ]

dict_coord = {
    'IMPER': {'lat': 43.87957, 'lon': 8.01652}, 'PTECO': {'lat': 44.04952, 'lon': 7.91473},
    'INASV': {'lat': 44.3062, 'lon': 8.48305}, 'CAIRM': {'lat': 44.40234, 'lon': 8.27224},
    'CFUNZ': {'lat': 44.40035, 'lon': 8.94591}, 'BUSAL': {'lat': 44.57129, 'lon': 8.94892},
    'CHIRI': {'lat': 44.31885, 'lon': 9.32978},
    'SPZIA': {'lat': 44.10703, 'lon': 9.82819}, 'VALIG': {'lat': 44.38313, 'lon': 9.5842},
    }

oggi = pd.to_datetime(pd.Timestamp.now().strftime('%Y-%m-%d 00:00:00'))
# oggi = pd.to_datetime('2025-08-17 00:00:00')
t2 = oggi + pd.Timedelta(days=3)
t1 = t2 - pd.Timedelta(days=1 + 3)

# %%
# Scrivo un metodo per prendere tutti i modelli che
# possono avere previsioni all'interno del range (t2-t1)

dict_modelli_meteo = {
    'ecita':
        {
            'range_previsionale_ore': 72,
            'nome_cartella_grib': 'ECMWF',
            'nome_grib': 'ecmf_0.1_REPLACE_181x161_2_20_34_50_undef_undef.grb'
            },
    'icon2i':
        {
            'range_previsionale_ore': 72,
            'nome_cartella_grib': 'COSMO',
            'nome_grib': 'icon2i_REPLACE.grib2'
            },
    'molita15sfc':
        {
            'range_previsionale_ore': 48,
            'nome_cartella_grib': 'BOLAM',
            'nome_grib': 'molita15sfc_REPLACE.grib2'
            },
    'bo08':
        {
            'range_previsionale_ore': 72,
            'nome_cartella_grib': 'BOLAM',
            'nome_grib': 'bo08_REPLACE.grib2'
            },
    }

giorni_in_t2_t1 = [x.strftime(format='%Y%m%d%H') for x in pd.date_range(t1, t2, freq='6h')]

dict_grib = {x: [] for x in dict_modelli_meteo.keys()}
dict_estazioni = {}

print(f'*** {t1} - {t2} ***\n')
for modello in dict_modelli_meteo.keys():
    
    for giorno in giorni_in_t2_t1:
        nome_grib = dict_modelli_meteo[modello]['nome_grib'].replace('REPLACE', giorno)
        anno, mese, giorno, ora = giorno[:4], giorno[4:6], giorno[6:8], giorno[8:]
        percorso_grib = f"{cartella_ARC_STORICO}/{dict_modelli_meteo[modello]['nome_cartella_grib']}/{anno}/{mese}/{giorno}/{nome_grib}"
        
        if os.path.exists(percorso_grib):
            print(f"{nome_grib:<55}: {pd.to_datetime(f'{anno}-{mese}-{giorno} {ora}:00:00')} - {pd.to_datetime(f'{anno}-{mese}-{giorno} {ora}:00:00') + pd.Timedelta(hours=dict_modelli_meteo[modello]['range_previsionale_ore'])}")
            
            dict_estazioni[percorso_grib] = {}
            
            for stazione in stazioni_bollettino:
                dict_estazioni[percorso_grib][stazione] = None
            
    print()
    
# %%
# Estrazione
n_punti = 1

for percorso_grib in dict_estazioni.keys():
    print(percorso_grib)
    
    for stazione in stazioni_bollettino:
        try:
            if 'ECMWF' in percorso_grib:
                diz = f_estrazione_ecmwf(percorso_grib, 't2m', dict_coord[stazione]['lat'], dict_coord[stazione]['lon'], n_punti=n_punti)
            
            elif 'BOLAM' in percorso_grib:
                diz = f_estrazione_bolam_moloch(percorso_grib, 't2m', dict_coord[stazione]['lat'], dict_coord[stazione]['lon'], n_punti=n_punti)
                
            elif 'COSMO' in percorso_grib:
                diz = f_estrazione_icon2i(percorso_grib, 't2m', dict_coord[stazione]['lat'], dict_coord[stazione]['lon'], n_punti=n_punti)

            diz['df_estrazione'] = diz['df_estrazione'].mean(axis=1)
            dict_estazioni[percorso_grib][stazione] = diz
            
        except TypeError:
            # TypeError: Index(...) must be called with a collection of some kind, Timestamp('2025-08-12 06:00:00') was passed
            # Qualcuno ha ancora l'analisi
            print(f'Errore con il file {percorso_grib}')
            pass
  
# %%
### Query e plot

t1q = t1.strftime(format='%Y%m%d%H%M')
t2q = t2.strftime(format='%Y%m%d%H%M')

query = f"""
select
data.code,
to_char(data.dtrf, 'YYYY-MM-DD HH24:MI:SS') as tempo,

tempm/10 as TMEAN

from data, anag where
data.code = anag.code and
data.code in {tuple(stazioni_bollettino)} and
anag.region = 'LIGURIA' and
data.dtrf between to_date('{t1q}', 'YYYYMMDDHH24MI') and to_date('{t2q}', 'YYYYMMDDHH24MI')

"""

df_query = pd.read_sql(query, con=connessione)
df_query = df_query.set_index('TEMPO')
df_query.index = pd.to_datetime(df_query.index)
df_query.index.name = ''

###############
###############

# plt.rcParams['axes.prop_cycle'] = plt.cycler(color=[
#     'tab:blue', 'tab:orange', 'tab:green', 'tab:red',
#     'tab:purple', 'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan'
# ])

colori = pd.read_csv(f'{cartella_lavoro}/colori_per_alessia.csv', header=None)

dict_posizione_stazione_plot = {
    'IMPER': (0, 0), 'PTECO': (0, 1),
    'INASV': (1, 0), 'CAIRM': (1, 1),
    'CFUNZ': (2, 0), 'BUSAL': (2, 1),
    'CHIRI': (3, 0),
    'SPZIA': (4, 0), 'VALIG': (4, 1)
    }

fig, axs = plt.subplots(nrows=5, ncols=2, figsize=(10, 12), sharex=True, sharey=True)

for stazione in stazioni_bollettino:
    ax = axs[dict_posizione_stazione_plot[stazione]]
    
    df_ensemble = pd.DataFrame()
    for c, percorso_grib in enumerate(dict_estazioni):
        t = dict_estazioni[percorso_grib][stazione]['df_estrazione'] - 273.15
        t = t.loc[:t2]
        
        if 'ECMWF' in percorso_grib:
            nome_grib = f"ecita_{percorso_grib.split('/')[-1].split('.')[1].split('_')[1]}"
        else:
            nome_grib = percorso_grib.split('/')[-1].split('.')[0]
            
        # t.columns = [nome_grib]
        t.columns = ['']
        df_ensemble = pd.concat([df_ensemble, t], axis=1)
        t.plot(ax=ax, alpha=0.3, lw=0.5, zorder=10, color=colori.loc[c], legend=False)#, label=nome_grib)
    
    df_ensemble = df_ensemble.sort_index()
    df_ensemble = df_ensemble.interpolate(method='linear', axis=0) # ??? Con n_punti=8 i tempi sono disordinati
    previsione_ensemble = df_ensemble.mean(axis=1)
    previsione_ensemble.plot(ax=ax, lw=1.5, zorder=20, color='tab:red', legend=False, label='Ensemble')
    
    df_obs = df_query[df_query['CODE'] == stazione]['TMEAN']
    df_obs.name = 'osservato'
    df_obs = df_obs.loc[[x for x in df_obs.index if x.minute == 0]]
    df_obs.plot(ax=ax, c='black', ls='--', lw=1.5, zorder=20)
    
    ax.margins(0)
    ax.set_ylim(10, 30)
    ax.tick_params(axis='x', which='both', bottom=True, top=False, labelbottom=True)
    ax.tick_params(axis='x', labelsize=6)
    ax.set_title(stazione)
        
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_color('black')
    
# Legenda comune nel posto vuoto
axs[3, 1].axis('off')
handles, labels = [], []
h, l = axs[0, 0].get_legend_handles_labels()
handles += h
labels += l
axs[3, 1].legend(handles, labels, loc='center', ncol=1, fontsize=12, labelspacing=1.2, handlelength=1.5)

plt.savefig(f"./{oggi.strftime('%Y-%m-%d')}.png", dpi=300, format='png', bbox_inches='tight')
# plt.show()
plt.close()

print('\n\nDone')
