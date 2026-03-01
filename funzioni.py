
import cfgrib
import cx_Oracle

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.font_manager as mfont

from haversine import haversine, Unit

#  ______               _             _ 
# |  ____|             (_)           (_)
# | |__ _   _ _ __  _____  ___  _ __  _ 
# |  __| | | | '_ \|_  / |/ _ \| '_ \| |
# | |  | |_| | | | |/ /| | (_) | | | | |
# |_|   \__,_|_| |_/___|_|\___/|_| |_|_|


def f_settaggio_db():
    dsnStr = cx_Oracle.makedsn('cfmi_db.regione.liguria.it', '1522', 'cfmi')
    connessione = cx_Oracle.connect(user='cmi', password='cmi', dsn=dsnStr)
    
    # cursore = connessione.cursor()

    return connessione
    
    
def f_font_Helvetica():
    font_files = mfont.findSystemFonts(fontpaths='../Helvetica')
    for font_file in font_files:
        mfont.fontManager.addfont(font_file)
        
    plt.rc('font', family='Helvetica', weight='normal', size=8)
    
    
def f_rot(a):
    """Ritorna un array ruotato e trasposto per la corretta estrazione dei punti del modello.

    Parameters
    ----------
    a : numpy.array
        array originale.

    Returns
    -------
    a : numpy.array
        array ruotato e trasposto.

    """
    return np.rot90(a.T, 1)


def f_dataframe_ds_variabili(lista_ds):
    """Ritorna il dataframe che lega dataset alle variabili.

    Parameters
    ----------
    lista_ds : list
        Lista che contiene i vari dataset.

    Returns
    -------
    df_attributi : pandas.core.frame.DataFrame
        Il dataframe che contiene gli attributi, oltre
        all'indice del dataset che contiene quella variabile.

    """
    df_attrs = pd.DataFrame()

    for i, ds in enumerate(lista_ds):
        for v in [x for x in ds.data_vars]:
            df_attrs = pd.concat([df_attrs, pd.DataFrame({**{'id_ds': i}, **ds[v].attrs}, index=[v])])

    ### Elimino le colonne i cui valori sono comuni a tutte le righe
    for i in df_attrs:
        if len(set(df_attrs[i].tolist())) == 1:
            df_attrs = df_attrs.drop(columns=[i])

    df_attrs = df_attrs.drop(columns=['long_name']) # doppione di 'GRIB_name'
    df_attrs = df_attrs.drop(columns=['standard_name']) # doppione di 'GRIB_cfName'
    df_attrs = df_attrs.drop(columns=['GRIB_cfName']) # non ha importanza, sono quasi tutti 'unknown'
    df_attrs = df_attrs.drop(columns=['units']) # doppione di 'GRIB_units'
    df_attrs = df_attrs.drop(columns=['GRIB_shortName', 'GRIB_cfVarName']) # doppioni dell'index

    if 'GRIB_dataType' not in df_attrs:
        df_attrs['GRIB_dataType'] = 'fc' # Nei grib più recenti 'an' e 'fc' sono uniti

    return df_attrs


def f_estrazione_ecmwf(percorso, nome_var, lat, lon, n_punti=1, calcolo_distanze='haversine'):
    r"""Ritorna un dataframe con i dati estratti degli 'n_punti' più vicini.

     ___ ___ __  ____      _____
    | __/ __|  \/  \ \    / / __|
    | _| (__| |\/| |\ \/\/ /| _|
    |___\___|_|  |_| \_/\_/ |_|


    Parameters
    ----------
    percorso : str
        Percorso del file.
    nome_var : str
        Nome della variabile da estrarre.
    lat : float
        Latitudine del punto.
    lon : float
        Longitudine del punto.
    n_punti : int
        Numero di punti più vicini da estrarre. Default value is 1.
    calcolo_distanze : str
        Metodo di calcolo per le distanze dal punto (lat, lon). Default value is 'numpy'.

    Returns
    -------
    dict :
        df_estrazione : pandas.core.frame.DataFrame
            Dataframe estratto.
        df_lat_lon_min : pandas.core.frame.DataFrame
            Dataframe con i valori lat/lon minimi.

    """
    lista_ds = cfgrib.open_datasets(percorso, backend_kwargs={'indexpath': f"/tmp/{percorso.split('/')[-1]}_lista_ds.idx", 'decode_timedelta': True})

    df_attrs = f_dataframe_ds_variabili(lista_ds)

    indice_lista_ds = df_attrs.loc[df_attrs.index == nome_var]['id_ds'].iloc[0]

    tempi = pd.to_datetime(lista_ds[indice_lista_ds]['valid_time'].values)
    lon_2D, lat_2D = np.meshgrid(lista_ds[indice_lista_ds]['longitude'].values, lista_ds[indice_lista_ds]['latitude'].values)

    ds_var = lista_ds[indice_lista_ds][nome_var]

    if calcolo_distanze == 'haversine':
        haversine_vettoriale = np.vectorize(lambda lat0, lon0: haversine((lat, lon), (lat0, lon0), unit=Unit.KILOMETERS))
        distanze_2D = haversine_vettoriale(lat_2D, lon_2D)
    elif calcolo_distanze == 'numpy':
        distanze_2D = (np.abs(lon_2D - lon) + np.abs(lat_2D - lat))

    # plt.imshow(distanze_2D)
    distanze_1D = np.sort(distanze_2D.flatten())

    df_estrazione = pd.DataFrame(np.nan, index=tempi, columns=[x for x in range(n_punti)])
    df_lat_lon_min = pd.DataFrame(np.nan, index=['obs'] + [x for x in range(n_punti)], columns=['lat_min', 'lon_min'])
    df_lat_lon_min.loc['obs'] = [lat, lon]

    for n, dist in zip(range(n_punti), distanze_1D):
        ind_lat_min, ind_lon_min = np.where(distanze_2D == distanze_1D[n])
        df_estrazione[n] = ds_var.values[:, ind_lat_min, ind_lon_min].squeeze()
        df_lat_lon_min.loc[n] = [lat_2D[ind_lat_min, ind_lon_min][0], lon_2D[ind_lat_min, ind_lon_min][0]]

    return {'df_estrazione': df_estrazione, 'df_lat_lon_min': df_lat_lon_min}



def f_estrazione_bolam_moloch(percorso, nome_var, lat, lon, n_punti=1, calcolo_distanze='numpy'):
    r"""Ritorna un dataframe con i dati estratti degli 'n_punti' più vicini.

     ___  ___  _      _   __  __         __  __  ___  _    ___   ___ _  _         __  __  ___  _    ___   ___ _  _     __
    | _ )/ _ \| |    /_\ |  \/  |  ___  |  \/  |/ _ \| |  / _ \ / __| || |  ___  |  \/  |/ _ \| |  / _ \ / __| || |___/ _|__
    | _ \ (_) | |__ / _ \| |\/| | |___| | |\/| | (_) | |_| (_) | (__| __ | |___| | |\/| | (_) | |_| (_) | (__| __ (_-<  _/ _|
    |___/\___/|____/_/ \_\_|  |_|       |_|  |_|\___/|____\___/ \___|_||_|       |_|  |_|\___/|____\___/ \___|_||_/__/_| \__|


    Parameters
    ----------
    percorso : str
        Percorso del file.
    nome_var : str
        Nome della variabile da estrarre.
    lat : float
        Latitudine del punto.
    lon : float
        Longitudine del punto.
    n_punti : int
        Numero di punti più vicini da estrarre. Default value is 1.
    calcolo_distanze : str
        Metodo di calcolo per le distanze dal punto (lat, lon). Default value is 'numpy'.

    Returns
    -------
    dict :
        df_estrazione : pandas.core.frame.DataFrame
            Dataframe estratto.
        df_lat_lon_min : pandas.core.frame.DataFrame
            Dataframe con i valori lat/lon minimi.

    """
    lista_ds = cfgrib.open_datasets(percorso, backend_kwargs={'indexpath': f"/tmp/{percorso.split('/')[-1]}_lista_ds.idx", 'decode_timedelta': True})

    df_attrs = f_dataframe_ds_variabili(lista_ds)

    indice_lista_ds = df_attrs.loc[df_attrs.index == nome_var]['id_ds'].iloc[0]

    tempi = pd.to_datetime(lista_ds[indice_lista_ds]['valid_time'].values)
    lon_2D, lat_2D = f_rot(lista_ds[indice_lista_ds]['longitude'].values), f_rot(lista_ds[indice_lista_ds]['latitude'].values)

    ds_var = lista_ds[indice_lista_ds][nome_var]

    if calcolo_distanze == 'haversine':
        haversine_vettoriale = np.vectorize(lambda lat0, lon0: haversine((lat, lon), (lat0, lon0), unit=Unit.KILOMETERS))
        distanze_2D = haversine_vettoriale(lat_2D, lon_2D)
    elif calcolo_distanze == 'numpy':
        distanze_2D = (np.abs(lon_2D - lon) + np.abs(lat_2D - lat))

    # plt.imshow(distanze_2D)
    distanze_1D = np.sort(distanze_2D.flatten())

    df_estrazione = pd.DataFrame(np.nan, index=tempi, columns=[x for x in range(n_punti)])
    df_lat_lon_min = pd.DataFrame(np.nan, index=['obs'] + [x for x in range(n_punti)], columns=['lat_min', 'lon_min'])
    df_lat_lon_min.loc['obs'] = [lat, lon]

    for n, dist in zip(range(n_punti), distanze_1D):
        ind_lat_min, ind_lon_min = np.where(distanze_2D == distanze_1D[n])
        df_estrazione[n] = f_rot(ds_var.values)[ind_lat_min, ind_lon_min, :].squeeze()
        df_lat_lon_min.loc[n] = [lat_2D[ind_lat_min, ind_lon_min][0], lon_2D[ind_lat_min, ind_lon_min][0]]

    return {'df_estrazione': df_estrazione, 'df_lat_lon_min': df_lat_lon_min}


def f_estrazione_icon2i(percorso, nome_var, lat, lon, n_punti=1, calcolo_distanze='numpy'):
    r"""Ritorna un dataframe con i dati estratti degli 'n_punti' più vicini.

     ___ ___ ___  _  _ ___ _
    |_ _/ __/ _ \| \| |_  |_)
     | | (_| (_) | .` |/ /| |
    |___\___\___/|_|\_/___|_|


    Parameters
    ----------
    percorso : str
        Percorso del file.
    nome_var : str
        Nome della variabile da estrarre.
    lat : float
        Latitudine del punto.
    lon : float
        Longitudine del punto.
    n_punti : int
        Numero di punti più vicini da estrarre. Default value is 1.
    calcolo_distanze : str
        Metodo di calcolo per le distanze dal punto (lat, lon). Default value is 'numpy'.

    Returns
    -------
    dict :
        df_estrazione : pandas.core.frame.DataFrame
            Dataframe estratto.
        df_lat_lon_min : pandas.core.frame.DataFrame
            Dataframe con i valori lat/lon minimi.

    """
    lista_ds = cfgrib.open_datasets(percorso, backend_kwargs={'indexpath': f"/tmp/{percorso.split('/')[-1]}_lista_ds.idx", 'decode_timedelta': True})
    
    df_attrs = f_dataframe_ds_variabili(lista_ds)
    
    indice_lista_ds = df_attrs.loc[df_attrs.index == 't2m']['id_ds'].iloc[0]
    
    tempi = pd.to_datetime(lista_ds[indice_lista_ds]['valid_time'].values)
    lon_2D, lat_2D = np.meshgrid(lista_ds[indice_lista_ds]['longitude'].values, lista_ds[indice_lista_ds]['latitude'].values)
    lon_2D, lat_2D = f_rot(lon_2D), f_rot(lat_2D)
    
    ds_var = lista_ds[indice_lista_ds]['t2m']
    
    if calcolo_distanze == 'haversine':
        haversine_vettoriale = np.vectorize(lambda lat0, lon0: haversine((lat, lon), (lat0, lon0), unit=Unit.KILOMETERS))
        distanze_2D = haversine_vettoriale(lat_2D, lon_2D)
    elif calcolo_distanze == 'numpy':
        distanze_2D = (np.abs(lon_2D - lon) + np.abs(lat_2D - lat))    
    
    # plt.imshow(distanze_2D)
    distanze_1D = np.sort(distanze_2D.flatten())    
    
    df_estrazione = pd.DataFrame(np.nan, index=tempi, columns=[x for x in range(n_punti)])
    df_lat_lon_min = pd.DataFrame(np.nan, index=['obs'] + [x for x in range(n_punti)], columns=['lat_min', 'lon_min'])
    df_lat_lon_min.loc['obs'] = [lat, lon]    
    
    for n, dist in zip(range(n_punti), distanze_1D):
        ind_lat_min, ind_lon_min = np.where(distanze_2D == distanze_1D[n])
        df_estrazione[n] = f_rot(ds_var.values)[ind_lat_min, ind_lon_min, :].squeeze()
        df_lat_lon_min.loc[n] = [lat_2D[ind_lat_min, ind_lon_min][0], lon_2D[ind_lat_min, ind_lon_min][0]]

    return {'df_estrazione': df_estrazione, 'df_lat_lon_min': df_lat_lon_min}

