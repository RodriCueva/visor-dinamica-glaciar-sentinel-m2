"""Cálculos tabulares de la serie Sentinel M2, sin combinar fuentes."""
import numpy as np
import pandas as pd

YEARS = list(range(2016, 2027))
REF_YEARS = [2016, 2020, 2024]
UH_NAMES = dict(zip(map(str, range(1,12)), ['Huaura','Mantaro','Huaral','Chillón','Rímac','Lurín','Mala','Cañete','Alto Huallaga','Perené','Pachitea']))
EXPECTED = [99.595744,128.308494,178.399410,104.823024,93.608268,109.330212,101.119364,99.781671,74.824968,104.096493,96.959662]

def norm(s):
    return s.astype('string').str.strip().str.replace(r'^([0-9]+)\.0+$',r'\1',regex=True)

def tasas(series, a, b, key='ID_AMBITO'):
    if b <= a: raise ValueError('El año final debe ser mayor al inicial.')
    d=series[series.ANIO.between(a,b)].copy()
    p=d.pivot(index=key,columns='ANIO',values='AREA_GLAC_KM2').reindex(columns=range(a,b+1))
    first=p[a]; last=p[b]
    out=pd.DataFrame({'AREA_INICIAL_KM2':first,'AREA_FINAL_KM2':last,
                      'PERDIDA_NETA_KM2':first-last,
                      'TASA_KM2_ANIO':(first-last)/(b-a),
                      'TASA_REL_PCT_ANIO':(first-last)/first.where(first>0)*100/(b-a),
                      'PERDIDA_REL_PCT':(first-last)/first.where(first>0)*100,
                      'N_ANIOS':p.notna().sum(axis=1),'PRESENCIA':p.gt(0).any(axis=1)})
    terr=d.groupby(key).AREA_AMBITO_KM2.first()
    out['TASA_TERR_PP_ANIO']=out.TASA_KM2_ANIO/terr.where(terr>0)*100
    # Mediana de pendientes de pares: todos los años seleccionados, sin descartar picos.
    v=p.to_numpy(dtype=float); slopes=[]
    for j in range(v.shape[1]):
        for i in range(j): slopes.append((v[:,i]-v[:,j])/(j-i))
    out['TASA_ROBUSTA_KM2_ANIO']=np.median(np.array(slopes),axis=0)
    complete=out.N_ANIOS.eq(b-a+1)
    out.loc[~complete,['TASA_KM2_ANIO','TASA_REL_PCT_ANIO','TASA_TERR_PP_ANIO','TASA_ROBUSTA_KM2_ANIO','PERDIDA_NETA_KM2','PERDIDA_REL_PCT']]=np.nan
    rate=out.TASA_KM2_ANIO
    out['CONDICION']=np.select([~complete,~out.PRESENCIA,rate>1e-12,rate< -1e-12],['Sin datos completos','Sin registro glaciar','Reducción cartografiada','Incremento cartografiado'],default='Sin cambio neto')
    out['ANIO_INICIAL']=a; out['ANIO_FINAL']=b
    if {'AREA_INF_KM2','AREA_SUP_KM2'}.issubset(d):
        e=d[d.ANIO.eq(a)].set_index(key); f=d[d.ANIO.eq(b)].set_index(key)
        out['TASA_INF_KM2_ANIO']=(e.AREA_INF_KM2-f.AREA_SUP_KM2)/(b-a)
        out['TASA_SUP_KM2_ANIO']=(e.AREA_SUP_KM2-f.AREA_INF_KM2)/(b-a)
        out.loc[~complete,['TASA_INF_KM2_ANIO','TASA_SUP_KM2_ANIO']]=np.nan
    return out.reset_index()

def resumen(series, level):
    """Sumas de áreas y de escenarios, nunca media de tasas micro."""
    cols=['AREA_GLAC_KM2','AREA_INF_KM2','AREA_SUP_KM2','AREA_AMBITO_KM2']
    cols=[c for c in cols if c in series]
    d=series.copy()
    d['ID_AMBITO']=d.ID_UH if level=='UH' else 'AE'
    out=d.groupby(['ID_AMBITO','ANIO'],as_index=False)[cols].sum(min_count=1)
    out['COB_PCT']=out.AREA_GLAC_KM2/out.AREA_AMBITO_KM2*100
    return out

def concordancia(a,b,c):
    """a: M2, b: referencia, c: área común. Comparación cartográfica."""
    u=a+b-c
    return {'AREA_M2_KM2':a,'AREA_REF_KM2':b,'COMUN_KM2':c,
            'COMISION_KM2':max(0,a-c),'OMISION_KM2':max(0,b-c),
            'DIF_KM2':a-b,'DIF_PCT':(a-b)/b*100 if b>0 else np.nan,
            'ERROR_ABS_KM2':abs(a-b),'ERROR_ABS_PCT':abs(a-b)/b*100 if b>0 else np.nan,
            'DISCREPANCIA_ESPACIAL_KM2':max(0,a+b-2*c),
            'IOU_PCT':100*c/u if u>0 else np.nan,
            'F1_PCT':200*c/(a+b) if a+b>0 else np.nan,
            'PRECISION_PCT':100*c/a if a>0 else np.nan,
            'SENSIBILIDAD_PCT':100*c/b if b>0 else np.nan}
