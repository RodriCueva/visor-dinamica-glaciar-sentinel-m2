"""Visor Sentinel M2; ejecución: streamlit run app.py."""
from pathlib import Path
import sqlite3, json, io
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
import folium
from folium.plugins import Fullscreen
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid
from html import escape
import altair as alt
import streamlit as st
from streamlit_folium import st_folium
from modelo import *

st.set_page_config(page_title='Dinámica glaciar · Sentinel-2 M2',layout='wide',page_icon='🏔️')
D=Path(__file__).resolve().parent/'datos'
DB=D/'BD_SENTINEL.sqlite'; LIM=D/'limites.gpkg'; G=D/'glaciares.gpkg'
if not all(p.exists() for p in [DB,LIM,G,D/'metadatos.json']):
    st.error('Faltan los productos de datos. Ejecuta preparar_bd.py antes de abrir el visor.'); st.stop()
cfg=json.loads((D/'metadatos.json').read_text(encoding='utf-8'))
st.markdown("""<style>
.block-container {padding-top:2.2rem; padding-bottom:2rem; max-width:1700px;}
[data-testid="stMetricValue"] {font-size:1.65rem;}
[data-testid="stSidebar"] {background:#eef3f6;}
h1,h2,h3 {color:#234b5a;}
</style>""",unsafe_allow_html=True)
@st.cache_data
def table(name,version):
    with sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True) as c: d=pd.read_sql_query(f'SELECT * FROM "{name}"',c)
    for k in ['ID_MICRO','ID_UH','ID_AMBITO']:
        if k in d: d[k]=norm(d[k])
    return d
def tb(name):return table(name,DB.stat().st_mtime_ns)
@st.cache_data
def geo(path,layer,where,version):
    if layer not in pyogrio.list_layers(path)[:,0]: return gpd.GeoDataFrame(geometry=gpd.GeoSeries([],crs='EPSG:32718'),crs='EPSG:32718')
    d=pyogrio.read_dataframe(path,layer=layer,where=where)
    for k in ['ID_MICRO','ID_UH']:
        if k in d: d[k]=norm(d[k])
    return d
def readgeo(path,layer,where=None): return geo(path,layer,where,path.stat().st_mtime_ns)

series_micro=tb('SERIE_MICRO'); meta=tb('META_MICRO'); uhmeta=tb('META_UH')
hist=series_micro.groupby('ID_MICRO').AREA_GLAC_KM2.max()
st.title('Visor de dinámica glaciar')
st.caption('Sentinel-2 · Método propio M2 · 2016–2026 · Andes centrales del Perú')
st.sidebar.header('Exploración')
page=st.sidebar.radio('Módulo',['Series temporales','Tasas de retroceso','Concordancia y confiabilidad','Descarga de datos'])
st.sidebar.divider()
st.sidebar.header('Ámbito de consulta')
# La microcuenca queda sin seleccionar al entrar al ámbito.
# Cambiar de UH o volver al mapa no selecciona automáticamente la primera.
for key, value in [('micro_selected',None),('micro_epoch',0),('micro_error','')]:
    st.session_state.setdefault(key,value)

def clear_micro():
    st.session_state.micro_selected=None
    st.session_state.micro_epoch+=1
    st.session_state.micro_error=''
    st.session_state.micro_search=''

def search_micro():
    wanted=st.session_state.get('micro_search','').strip()
    wanted=norm(pd.Series([wanted])).iloc[0]
    found=meta[meta.ID_MICRO==wanted]
    if found.empty:
        st.session_state.micro_error='ID no encontrado. Comprueba el código de la microcuenca.'
        return
    # La búsqueda es global; cambia de UH cuando el ID pertenece a otra.
    st.session_state.uh_scope=found.ID_UH.iloc[0]
    st.session_state.micro_selected=found.ID_MICRO.iloc[0]
    st.session_state.micro_error=''
    st.session_state.micro_epoch+=1

level_label=st.sidebar.radio('Nivel',['Área de estudio','Unidad hidrográfica','Microcuenca'],key='scope_level',on_change=clear_micro)
level={'Área de estudio':'AE','Unidad hidrográfica':'UH','Microcuenca':'MICRO'}[level_label]
uid=None; mid=None
uh_names=uhmeta.set_index('ID_UH').NOM_UH.to_dict()
if level!='AE':
    uhids=uhmeta.ID_UH.tolist()
    if st.session_state.get('uh_scope') not in uhids:
        st.session_state.uh_scope=uhids[0]
    uid=st.sidebar.selectbox('Unidad hidrográfica',uhids,format_func=lambda x:uh_names[x],key='uh_scope',on_change=clear_micro)
if level=='MICRO':
    subset=meta[meta.ID_UH==uid].copy()
    subset['H']=subset.ID_MICRO.map(hist).fillna(0)>0
    st.sidebar.caption(f'{len(subset):,} microcuencas · {int(subset.H.sum())} con registro glaciar (2016–2026).')
    st.sidebar.text_input('Buscar ID_MICRO',placeholder='Ej. 201037',key='micro_search')
    st.sidebar.button('Buscar microcuenca',on_click=search_micro,use_container_width=True)
    if st.session_state.micro_error:
        st.sidebar.warning(st.session_state.micro_error)
    st.sidebar.button('Mostrar todas las microcuencas',on_click=clear_micro,use_container_width=True)
    if st.session_state.micro_selected in set(subset.ID_MICRO):
        mid=st.session_state.micro_selected
        st.sidebar.success(f'Microcuenca: {mid}')
    else:
        st.session_state.micro_selected=None
base=st.sidebar.selectbox('Mapa base',['Relieve (Esri)','Imagen satelital (Esri)','OpenStreetMap','Sin mapa base'])
st.sidebar.caption('Fuente principal: Sentinel-2 M2. INAIGEM se utiliza como puntos de referencia y en la evaluación de concordancia, nunca sustituye años.')

def dload(d,name,label='Descargar CSV'):
    st.download_button(label,d.to_csv(index=False).encode('utf-8-sig'),name,'text/csv',key='dl_'+name)
def fmt(v,d=3,suffix=''):
    return 'No disponible' if pd.isna(v) else f'{v:,.{d}f}' + suffix
def make_map(g,base_override=None):
    m=folium.Map(tiles=None,control_scale=True)
    selected_base=base if base_override is None else base_override
    if selected_base=='OpenStreetMap':folium.TileLayer('OpenStreetMap').add_to(m)
    elif selected_base!='Sin mapa base':
        service='World_Topo_Map' if selected_base=='Relieve (Esri)' else 'World_Imagery'
        folium.TileLayer(f'https://server.arcgisonline.com/ArcGIS/rest/services/{service}/MapServer/tile/{{z}}/{{y}}/{{x}}',attr='Tiles © Esri',name=selected_base).add_to(m)
    b=g.to_crs(4326).total_bounds
    m.fit_bounds([[b[1],b[0]],[b[3],b[2]]],padding=(12,12))
    Fullscreen(position='topright').add_to(m)
    return m
def polygonal(geom):
    """Conserva solo superficies; las líneas y contactos puntuales no son área."""
    if geom is None or geom.is_empty:
        return Polygon()
    if not geom.is_valid:
        geom=make_valid(geom)
    if geom.geom_type in ('Polygon','MultiPolygon'):
        return geom
    if geom.geom_type=='GeometryCollection':
        pieces=[polygonal(part) for part in geom.geoms]
        return unary_union([part for part in pieces if not part.is_empty])
    return Polygon()

def polygon_frame(g,cols=(),tol=0):
    h=g[list(cols)+['geometry']].copy()
    if tol:
        h.geometry=h.geometry.simplify(tol,preserve_topology=True)
    h.geometry=h.geometry.map(polygonal)
    return h.loc[~h.geometry.is_empty & h.geometry.notna()].copy()

def geom_json(g,cols=(),tol=0):
    h=polygon_frame(g,cols,tol)
    return h.to_crs(4326).to_json(drop_id=True,na='null')

def outline(m,g,micro=False):
    data=geom_json(g,tol=8 if level=='AE' else 0)
    if not json.loads(data)['features']:
        return
    if micro:
        # Una sola capa con dos trazos superpuestos: negro de fondo,
        # blanco encima. El interior queda totalmente transparente.
        fg=folium.FeatureGroup(name='Límite de microcuenca')
        folium.GeoJson(data,style_function=lambda f:{
            'color':'#111111','weight':5.0,'opacity':1.0,'fill':False
        },interactive=False).add_to(fg)
        folium.GeoJson(data,style_function=lambda f:{
            'color':'#ffffff','weight':2.5,'opacity':1.0,'fill':False
        },interactive=False).add_to(fg)
        fg.add_to(m)
    else:
        folium.GeoJson(data,name='Límites',style_function=lambda f:{'color':'#294a54','weight':1.7,'fill':False},interactive=False).add_to(m)
def selection(year):
    return readgeo(G,f'M2_{year}',where)
YEAR_COLORS=dict(zip(YEARS,['#00b6db','#ff9b35','#dc57a7','#00b678','#ae84e9','#fb745a','#e5ca38','#1ed1d5','#e579cf','#92ce3b','#ee3145']))
def year_layer(m,g,yr,main=False):
    if g.empty:return
    color=YEAR_COLORS[yr]
    fg=folium.FeatureGroup(name=f'M2 {yr}')
    data=geom_json(g,tol=3 if level=='AE' else 0)
    if not json.loads(data)['features']:return
    folium.GeoJson(data,style_function=lambda f:{'color':'#30343b','weight':3.6 if main else 2.5,'fill':False},interactive=False).add_to(fg)
    folium.GeoJson(data,style_function=lambda f:{'color':color,'weight':2 if main else 1.6,'fillColor':color,'fillOpacity':.32 if main else .20,'dashArray':None if main else '6 4'},tooltip=f'M2 {yr}').add_to(fg)
    fg.add_to(m)
def map_view(m,key,height=500):
    folium.LayerControl(collapsed=True,position='bottomright').add_to(m)
    st_folium(m,use_container_width=True,height=height,key=key,returned_objects=[])
def series_chart(s,r,y=None):
    one=s[['ANIO','AREA_GLAC_KM2']].assign(Fuente='Sentinel-2 M2')
    two=r[['ANIO','AREA_GLAC_KM2']].assign(Fuente='INAIGEM')
    d=pd.concat([one,two],ignore_index=True)
    basec=alt.Chart(d).encode(x=alt.X('ANIO:O',title='Año',sort=YEARS,axis=alt.Axis(labelAngle=0)),y=alt.Y('AREA_GLAC_KM2:Q',title='Superficie cartografiada (km²)',scale=alt.Scale(zero=True)),tooltip=['ANIO','Fuente',alt.Tooltip('AREA_GLAC_KM2:Q',format='.6f',title='Área (km²)')])
    c=basec.transform_filter(alt.datum.Fuente=='Sentinel-2 M2').mark_line(color='#d8373d',strokeWidth=2.5)
    points=basec.mark_point(filled=True,size=75).encode(color=alt.Color('Fuente:N',scale=alt.Scale(domain=['Sentinel-2 M2','INAIGEM'],range=['#d8373d','#21aeb8']),legend=alt.Legend(orient='bottom',title=None)),shape=alt.Shape('Fuente:N',scale=alt.Scale(domain=['Sentinel-2 M2','INAIGEM'],range=['circle','diamond']),legend=None))
    chart=c+points
    if y is not None: chart+=basec.transform_filter((alt.datum.Fuente=='Sentinel-2 M2')&(alt.datum.ANIO==y)).mark_point(size=190,filled=False,stroke='#233d4a',strokeWidth=2)
    return chart.properties(height=355).configure_view(stroke=None)

# Vista inicial de microcuencas: mapa de consulta, no un filtro automático.
if level=='MICRO' and mid is None and page!='Descarga de datos':
    st.subheader(f'Microcuencas de {uh_names[uid]}')
    st.caption('Selecciona una microcuenca directamente en el mapa o busca su ID en el panel lateral.')
    overview=readgeo(LIM,'MICROCUENCAS',f"ID_UH = '{uid}'")
    overview['PRESENCIA_MAPA']=np.where(overview.ID_MICRO.map(hist).fillna(0)>0,'Con registro glaciar','Sin registro glaciar')
    colors={'Con registro glaciar':'#337da4','Sin registro glaciar':'#79a68d'}
    # Simplificación exclusivamente visual; los cálculos conservan la geometría original.
    display_geo=polygon_frame(overview,['ID_MICRO','PRESENCIA_MAPA'],tol=5)
    if display_geo.empty:
        st.warning('No se encontraron geometrías para esta unidad hidrográfica.')
        st.stop()
    m=make_map(display_geo)
    folium.GeoJson(
        geom_json(display_geo,['ID_MICRO','PRESENCIA_MAPA']),
        name='Microcuencas',
        style_function=lambda f:{'color':'#395c61','weight':0.85,'fillColor':colors[f['properties']['PRESENCIA_MAPA']],'fillOpacity':0.68},
        highlight_function=lambda f:{'color':'#172e3c','weight':2.8,'fillOpacity':0.85},
        tooltip=folium.GeoJsonTooltip(fields=['ID_MICRO','PRESENCIA_MAPA'],aliases=['ID_MICRO','Presencia glaciar'],sticky=True),
    ).add_to(m)
    mapcol,legendcol=st.columns([4,1.1],gap='medium')
    with mapcol:
        event=st_folium(m,use_container_width=True,height=590,
            key=f'micro_overview_{uid}_{base}_{st.session_state.micro_epoch}',
            returned_objects=['last_active_drawing','last_object_clicked'])
    with legendcol:
        st.markdown('**Presencia glaciar**')
        for label_,color_ in colors.items():
            st.markdown(f'<span style="display:inline-block;width:16px;height:16px;border:1px solid #52666d;border-radius:2px;background:{color_};vertical-align:middle"></span> {label_}',unsafe_allow_html=True)
        st.caption('Azul: superficie cartografiada por M2 en al menos un año de 2016–2026. Verde: sin registro durante este periodo.')
    event=event or {}
    drawing=event.get('last_active_drawing') or {}
    clicked=str((drawing.get('properties') or {}).get('ID_MICRO',''))
    valid_ids=set(display_geo.ID_MICRO)
    # Cuando la versión de streamlit-folium no devuelve las propiedades,
    # recuperamos el polígono a partir de las coordenadas pulsadas.
    if clicked not in valid_ids:
        xy=event.get('last_object_clicked')
        if xy and xy.get('lng') is not None and xy.get('lat') is not None:
            point=gpd.GeoSeries([Point(xy['lng'],xy['lat'])],crs='EPSG:4326').to_crs(display_geo.crs).iloc[0]
            positions=list(display_geo.sindex.query(point,predicate='intersects'))
            if positions:
                hits=display_geo.iloc[positions].sort_values('ID_MICRO')
                clicked=str(hits.ID_MICRO.iloc[0])
    if clicked in valid_ids:
        st.session_state.micro_selected=clicked
        st.session_state.micro_error=''
        st.rerun()
    st.stop()

# Descargas son tablas del nivel completo, sin exigir elegir un polígono.
id_='AE' if level=='AE' else uid if level=='UH' else mid
scope='Área de estudio' if level=='AE' else uh_names[uid] if level=='UH' else f'Microcuenca {mid} · {uh_names[uid]}' if mid else 'Microcuencas'
if page!='Descarga de datos':
    where=None if level=='AE' else f"ID_UH = '{uid}'" if level=='UH' else f"ID_MICRO = '{mid}'"
    bas=readgeo(LIM,'UH' if level!='MICRO' else 'MICROCUENCAS',where)
    sall=tb('SERIE_'+level); s=sall[sall.ID_AMBITO==id_].sort_values('ANIO')
    r=tb('REF_'+level); r=r[r.ID_AMBITO==id_].sort_values('ANIO')
    qa=tb('QA_'+level); qa=qa[qa.ID_AMBITO==id_].sort_values('ANIO')
    if bas.empty or s.empty:
        st.error('El ámbito seleccionado no tiene geometría o serie temporal disponible.')
        st.stop()
st.subheader(scope)

# Clases de tasas: 5 clases positivas por quintiles empíricos, sin forzar
# clases vacías si hay pocos valores o empates. Valores negativos separados.
RATE_EPS=1e-12
LOSS_COLORS=['#fff2a3','#ffcf58','#f89b39','#eb4c27','#a50f32']
LOSS_NAMES=['Muy bajo','Bajo','Moderado','Alto','Muy alto']
OTHER_CLASSES={
    'Incremento cartografiado':'#287bb5',
    'Sin cambio':'#d7e4ea',
    'Sin registro glaciar':'#e7e9e7',
    'Tasa no definida':'#666a73'
}
def rate_classes(rates,metric):
    values=pd.to_numeric(rates[metric],errors='coerce')
    present=rates.PRESENCIA.fillna(False).astype(bool)
    complete=rates.CONDICION.ne('Sin datos completos')
    positive=values[present & complete & np.isfinite(values) & (values>RATE_EPS)]
    cuts=np.unique(np.quantile(positive,[.2,.4,.6,.8,1],method='inverted_cdf')) if len(positive) else np.array([])
    if len(cuts)==1:
        names=['Reducción']; colors=[LOSS_COLORS[2]]
    else:
        inds=np.rint(np.linspace(0,4,len(cuts))).astype(int) if len(cuts) else []
        names=[LOSS_NAMES[i] for i in inds]; colors=[LOSS_COLORS[i] for i in inds]
    rows=[]
    for i,(upper,name,color) in enumerate(zip(cuts,names,colors)):
        lower=0 if i==0 else cuts[i-1]
        mask=(positive>lower)&(positive<=upper)
        rows.append({'name':name,'color':color,'lower':float(lower),'upper':float(upper),'n':int(mask.sum())})
    def classify(v,p,c):
        if not c:return 'Tasa no definida',OTHER_CLASSES['Tasa no definida']
        if not p:return 'Sin registro glaciar',OTHER_CLASSES['Sin registro glaciar']
        if not np.isfinite(v):return 'Tasa no definida',OTHER_CLASSES['Tasa no definida']
        if v< -RATE_EPS:return 'Incremento cartografiado',OTHER_CLASSES['Incremento cartografiado']
        if v<= RATE_EPS:return 'Sin cambio',OTHER_CLASSES['Sin cambio']
        i=min(int(np.searchsorted(cuts,v,side='left')),len(cuts)-1)
        return names[i],colors[i]
    classified=[classify(v,p,c) for v,p,c in zip(values,present,complete)]
    for name,color in OTHER_CLASSES.items():
        n=sum(1 for n_,_ in classified if n_==name)
        rows.append({'name':name,'color':color,'lower':None,'upper':None,'n':n})
    return classified,rows

def rate_legend(rows,label):
    st.markdown('**Leyenda de tasas**')
    st.caption(label)
    for row in rows:
        name=row['name']; color=row['color']
        if row['upper'] is not None:
            bounds=f"{row['lower']:.6g} < t ≤ {row['upper']:.6g}"
        elif name=='Incremento cartografiado':bounds='t < 0'
        elif name=='Sin cambio':bounds='t ≈ 0'
        elif name=='Sin registro glaciar':bounds='Sin superficie M2 en el periodo'
        else:bounds='Datos incompletos o denominador cero'
        st.markdown(f'<div style="display:flex;gap:8px;align-items:flex-start;margin:0 0 10px"><span style="width:18px;height:18px;flex:0 0 18px;border:1px solid #657581;border-radius:2px;background:{color};margin-top:2px"></span><div style="font-size:13px;line-height:1.35"><b>{escape(name)}</b><div>{escape(bounds)}</div><small>{row["n"]:,} ámbitos</small></div></div>',unsafe_allow_html=True)

if page=='Series temporales':
    col=st.columns([1,2])
    y=col[0].selectbox('Año principal',YEARS,index=10)
    overlay=col[1].multiselect('Años adicionales (M2)',[v for v in YEARS if v!=y],max_selections=4)
    row=s[s.ANIO==y].iloc[0]
    m=st.columns(3)
    m[0].metric(f'Superficie {y}',fmt(row.AREA_GLAC_KM2,5,' km²'))
    m[1].metric('Cobertura del ámbito',fmt(row.COB_PCT,4,' %'))
    m[2].metric('Superficie del ámbito',fmt(row.AREA_AMBITO_KM2,3,' km²'))
    left,right=st.columns([1.18,1])
    with left:
        m=make_map(bas)
        for yr in sorted(overlay):year_layer(m,selection(yr),yr)
        year_layer(m,selection(y),y,True)
        # Dibujar el límite al final para que permanezca visible.
        outline(m,bas,micro=(level=='MICRO'))
        map_view(m,f'series_{id_}_{y}_{base}_{overlay}',570)
        st.markdown(' · '.join(f'<span style="color:{YEAR_COLORS[yr]};font-weight:700">■</span> {yr}'+(' (principal)' if yr==y else '') for yr in [y]+sorted(overlay)),unsafe_allow_html=True)
        st.caption('Relleno semitransparente en todos los años M2. Borde continuo: año principal; borde discontinuo: años adicionales. Las zonas de superposición mezclan colores. Imagen base Esri/OSM no necesariamente contemporánea.')
    with right:
        st.markdown('**Serie temporal de superficie glaciar**')
        st.altair_chart(series_chart(s,r,y),use_container_width=True)
        st.caption('INAIGEM: solo tres inventarios de referencia; no se unen ni interpolan.')
        if not qa.empty and y in qa.ANIO.values:
            qr=qa[qa.ANIO==y].iloc[0]
            st.metric('Observación válida en zona de búsqueda',fmt(qr.COB_VALIDA_PCT,2,' %'))
        st.caption('Los incrementos interanuales pueden incluir nieve estacional; ausencia de registro no confirma ausencia física de hielo.')
    annual=s[['ANIO','AREA_GLAC_KM2','COB_PCT']].merge(r[['ANIO','AREA_GLAC_KM2']].rename(columns={'AREA_GLAC_KM2':'INAIGEM_KM2'}),on='ANIO',how='left')
    annual['VAR_KM2']=annual.AREA_GLAC_KM2.diff()
    st.dataframe(annual,hide_index=True,use_container_width=True)
    dload(annual.assign(ID_AMBITO=id_),f'serie_{level}_{id_}.csv')

elif page=='Tasas de retroceso':
    st.caption('Indicadores de cambio superficial cartografiado; no equivalen a mediciones de retroceso frontal ni balance de masa.')
    a,bcol=st.columns(2)
    a=a.selectbox('Año inicial',YEARS[:-1])
    ends=[v for v in YEARS if v>a]
    b=bcol.selectbox('Año final',ends,index=len(ends)-1,key=f'end_{a}')
    tt=tasas(s,a,b).iloc[0]
    cols=st.columns(4)
    cols[0].metric(f'Área {a}',fmt(tt.AREA_INICIAL_KM2,4,' km²'))
    cols[1].metric(f'Área {b}',fmt(tt.AREA_FINAL_KM2,4,' km²'))
    cols[2].metric('Reducción neta',fmt(tt.PERDIDA_NETA_KM2,4,' km²'))
    cols[3].metric('Tasa de pérdida',fmt(tt.TASA_KM2_ANIO,5,' km²/año'))
    c=st.columns(3)
    c[0].metric('Tasa relativa',fmt(tt.TASA_REL_PCT_ANIO,3,' %/año'))
    c[1].metric('Tasa territorial',fmt(tt.TASA_TERR_PP_ANIO,5,' pp/año'))
    c[2].metric('Tasa robusta (todos los años)',fmt(tt.TASA_ROBUSTA_KM2_ANIO,5,' km²/año'))
    st.caption('Positivo = reducción; negativo = incremento cartografiado. Tasa relativa: respecto al área inicial; territorial: respecto al área del ámbito. Tasa robusta: mediana de pendientes de todos los pares de años, invertida para que la pérdida sea positiva.')
    if 'TASA_INF_KM2_ANIO' in tt and pd.notna(tt.TASA_INF_KM2_ANIO):
        st.info(f"Sensibilidad geométrica ±{cfg['buffer_m']:g} m: tasa entre {tt.TASA_INF_KM2_ANIO:.5f} y {tt.TASA_SUP_KM2_ANIO:.5f} km²/año. Escenarios, no intervalo de confianza.")
    if not qa.empty:
        endpoint=qa[qa.ANIO.isin([a,b])]
        if not endpoint.empty:
            st.caption('Cobertura válida de zona de búsqueda: '+ ' · '.join(f"{int(row.ANIO)}: {fmt(row.COB_VALIDA_PCT,2,' %')}" for row in endpoint.itertuples()))
    if level=='MICRO':
        st.markdown('**Comparación espacial del periodo**')
        # Los contactos entre polígonos pueden producir GeometryCollection
        # con líneas y puntos; Folium espera GeoJSON con coordenadas.
        aa=polygonal(selection(a).geometry.union_all())
        bb=polygonal(selection(b).geometry.union_all())
        parts=[('Persistente',polygonal(aa.intersection(bb)),'#238781'),(f'Solo {a}',polygonal(aa.difference(bb)),'#d77b31'),(f'Solo {b}',polygonal(bb.difference(aa)),'#7853ae')]
        m=make_map(bas)
        for name,g,color in parts:
            if not g.is_empty:
                gg=gpd.GeoDataFrame(geometry=[g],crs=bas.crs)
                data=geom_json(gg)
                if json.loads(data)['features']:
                    folium.GeoJson(data,name=name,style_function=lambda f,c=color:{'color':c,'weight':1.5,'fillColor':c,'fillOpacity':.62}).add_to(m)
        outline(m,bas,micro=True)
        l,rcol=st.columns([1.15,1])
        with l:map_view(m,f'cambio_{id_}_{a}_{b}_{base}',470)
        with rcol:
            st.dataframe(pd.DataFrame([{'Clase':n,'Superficie (km²)':g.area/1e6} for n,g,c in parts]),hide_index=True)
            for n,g,c in parts:st.markdown(f'<span style="color:{c};font-weight:bold">■</span> {n}',unsafe_allow_html=True)
    st.divider()
    st.markdown('#### Distribución territorial de tasas')
    lvl=st.radio('Nivel del mapa de tasas',['Unidades hidrográficas','Microcuencas'],horizontal=True,index=1 if level=='MICRO' else 0)
    rl='UH' if lvl.startswith('Unidades') else 'MICRO'
    allseries=tb('SERIE_'+rl)
    if rl=='MICRO' and uid is not None: allseries=allseries[allseries.ID_UH==uid]
    rates=tasas(allseries,a,b)
    names=uhmeta.rename(columns={'ID_UH':'ID_AMBITO'}) if rl=='UH' else meta.rename(columns={'ID_MICRO':'ID_AMBITO'})
    rates=rates.merge(names[['ID_AMBITO','NOM_UH']],on='ID_AMBITO',how='left')
    metric_map={'Pérdida media (km²/año)':'TASA_KM2_ANIO','Pérdida relativa (%/año)':'TASA_REL_PCT_ANIO','Tasa territorial (pp/año)':'TASA_TERR_PP_ANIO','Tendencia robusta (km²/año)':'TASA_ROBUSTA_KM2_ANIO'}
    label=st.selectbox('Indicador cartográfico',list(metric_map),index=2 if rl=='MICRO' else 0)
    metric=metric_map[label]
    classified,legend_rows=rate_classes(rates,metric)
    rates['CLASE_CARTOGRAFICA']=[n for n,c in classified]
    rates['COLOR_MAPA']=[c for n,c in classified]
    wh=f"ID_UH = '{uid}'" if rl=='MICRO' and uid else None
    # Región completa: se dibujan los ámbitos con presencia y los casos
    # sin datos. El resto se representa con el fondo de las UH en gris.
    polygons=readgeo(LIM,'UH' if rl=='UH' else 'MICROCUENCAS',wh)
    fields=['ID_AMBITO',metric,'CONDICION','PRESENCIA','CLASE_CARTOGRAFICA','COLOR_MAPA','NOM_UH']
    polygons=polygons.rename(columns={'ID_UH' if rl=='UH' else 'ID_MICRO':'ID_AMBITO'}).drop(columns=['NOM_UH'],errors='ignore').merge(rates[fields],on='ID_AMBITO',how='left')
    background=readgeo(LIM,'UH',wh)
    if rl=='MICRO' and uid is None:
        polygons=polygons[polygons.PRESENCIA.fillna(False) | polygons.CLASE_CARTOGRAFICA.eq('Tasa no definida')]
    show_basemap=st.checkbox('Mostrar mapa base en distribución de tasas',value=False)
    rate_base=base if show_basemap else 'Sin mapa base'
    m=make_map(background,base_override=rate_base)
    if rl=='MICRO':
        folium.GeoJson(geom_json(background,tol=10),name='Área de las UH',style_function=lambda f:{'color':'#294a54','weight':1.6,'fillColor':'#e7e9e7','fillOpacity':0.78},interactive=False).add_to(m)
    data=geom_json(polygons,['ID_AMBITO','NOM_UH',metric,'CLASE_CARTOGRAFICA','COLOR_MAPA'],tol=8 if rl=='UH' else 5)
    if json.loads(data)['features']:
        folium.GeoJson(data,name='Tasas',style_function=lambda f:{'color':'#53616b','weight':0.65 if rl=='MICRO' else 1.4,'fillColor':f['properties'].get('COLOR_MAPA') or '#666a73','fillOpacity':0.93},highlight_function=lambda f:{'color':'#172e3c','weight':2.5,'fillOpacity':1},tooltip=folium.GeoJsonTooltip(fields=['ID_AMBITO','NOM_UH',metric,'CLASE_CARTOGRAFICA'],aliases=['ID','Unidad hidrográfica',label,'Clase'],localize=True)).add_to(m)
    if rl=='MICRO':
        outline(m,background)
    mapcol,legendcol=st.columns([3.6,1.25],gap='medium')
    with mapcol:
        map_view(m,f'tasas_{rl}_{uid}_{a}_{b}_{metric}_{rate_base}',590)
    with legendcol:
        rate_legend(legend_rows,label)
    st.caption('Las reducciones positivas se agrupan mediante quintiles de los valores positivos del ámbito y periodo elegidos. Los límites se recalculan al cambiar la selección; si existen empates o pocos valores, se muestran menos clases. No son umbrales físicos de riesgo. El gris claro representa ausencia de registro M2 en el periodo; en la vista regional se omiten sus límites internos.')
    st.caption('Los incrementos cartografiados (azul) no confirman avances glaciares. La clase se calcula a partir del indicador seleccionado, no exclusivamente del cambio entre los años extremos.')
    present=rates[rates.PRESENCIA].dropna(subset=[metric])
    if not present.empty:
        extremes=pd.concat([present.nlargest(10,metric),present.nsmallest(10,metric)]).drop_duplicates('ID_AMBITO').copy()
        if rl=='UH':extremes['Etiqueta']=extremes.NOM_UH
        else:extremes['Etiqueta']=extremes.ID_AMBITO
        st.altair_chart(alt.Chart(extremes).mark_bar().encode(x=alt.X(f'{metric}:Q',title=label),y=alt.Y('Etiqueta:N',sort='-x',title=None),color=alt.Color('COLOR_MAPA:N',scale=None,legend=None),tooltip=['Etiqueta',alt.Tooltip(f'{metric}:Q',format='.6g',title=label),'CLASE_CARTOGRAFICA']).properties(height=min(500,max(200,22*len(extremes)))),use_container_width=True)
    st.dataframe(rates.drop(columns='COLOR_MAPA').sort_values(metric,ascending=False),hide_index=True,use_container_width=True)
    dload(rates.drop(columns='COLOR_MAPA'),f'tasas_{rl}_{a}_{b}_{uid or "AE"}.csv')

elif page=='Concordancia y confiabilidad':
    st.markdown('#### Comparación con inventarios INAIGEM')
    acc=tb('CONCORDANCIA_INAIGEM');acc=acc[(acc.NIVEL==level)&(acc.ID_AMBITO==id_)].sort_values('ANIO')
    st.dataframe(acc[['ANIO','AREA_M2_KM2','AREA_REF_KM2','COMUN_KM2','OMISION_KM2','COMISION_KM2','DIF_KM2','DIF_PCT','ERROR_ABS_KM2','ERROR_ABS_PCT','DISCREPANCIA_ESPACIAL_KM2','IOU_PCT','F1_PCT','PRECISION_PCT','SENSIBILIDAD_PCT','CONDICION']],hide_index=True,use_container_width=True)
    st.caption('Concordancia cartográfica de los positivos; 2024 es referencia usada en el desarrollo de M2. No es exactitud independiente para los once años ni se extrapola su error.')
    dload(acc,f'concordancia_{level}_{id_}.csv')
    if level=='AE':
        with sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True) as conn:
            has_val=conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='VAL_2024_DOCUMENTADA'").fetchone()
        if has_val:
            st.markdown('**Evaluación espacial con bloques reservados (VAL, 2024)**')
            st.dataframe(tb('VAL_2024_DOCUMENTADA'),hide_index=True,use_container_width=True)
            st.caption('Resultado documentado de la evaluación original; no recalculado por este visor. Bloques espacialmente separados del entrenamiento/calibración; referencia INAIGEM, no validación de campo. Cobertura efectiva limitada de la zona segura no glaciar.')
    st.markdown('#### Sensibilidad geométrica de superficie')
    if cfg['buffer_m'] is not None:
        area=s[['ANIO','AREA_GLAC_KM2','AREA_INF_KM2','AREA_SUP_KM2']].copy()
        area['DELTA_INF_KM2']=area.AREA_GLAC_KM2-area.AREA_INF_KM2
        area['DELTA_SUP_KM2']=area.AREA_SUP_KM2-area.AREA_GLAC_KM2
        c=alt.Chart(area).encode(x=alt.X('ANIO:O',title='Año',axis=alt.Axis(labelAngle=0)))
        band=c.mark_area(color='#89b9c8',opacity=.35).encode(y=alt.Y('AREA_INF_KM2:Q',title='Superficie (km²)'),y2='AREA_SUP_KM2:Q')
        line=c.mark_line(color='#d8373d',point=True).encode(y='AREA_GLAC_KM2:Q',tooltip=['ANIO','AREA_GLAC_KM2','AREA_INF_KM2','AREA_SUP_KM2'])
        st.altair_chart((band+line).properties(height=300),use_container_width=True)
        st.caption(f"Escenarios de erosión y dilatación a ±{cfg['buffer_m']:g} m sobre las delimitaciones M2 disponibles, antes de intersectar por microcuenca. No son intervalos de confianza ni incluyen error por nieve estacional.")
        st.dataframe(area,hide_index=True);dload(area,f'sensibilidad_{level}_{id_}.csv')
    else:st.warning('Escenarios de borde no calculados.')
    st.markdown('#### Calidad de las observaciones Sentinel-2')
    if qa.empty:
        st.warning('Sin indicadores locales de calidad: falta configurar los mosaicos originales y la zona de búsqueda. No se asigna cobertura de 100 % ni nubosidad de 0 %.')
    else:
        qa2=qa[['ANIO','PIX_ZONA','PIX_VALIDOS','COB_VALIDA_PCT','SIN_OBS_VALIDA_PCT','CS_MEDIO','AREA_SIN_OBS_KM2']]
        st.line_chart(qa2.set_index('ANIO')[['COB_VALIDA_PCT']],y_label='% de zona de búsqueda con observación válida')
        st.dataframe(qa2,hide_index=True,use_container_width=True);dload(qa2,f'qa_{level}_{id_}.csv')
    st.caption('Cloud Score+ cs_cdf: puntaje de visibilidad (0–1), no porcentaje de nubosidad. El área sin observación válida incluye nubes, sombras, falta de datos y otros motivos; no se puede recuperar el porcentaje de nubes de las escenas originales a partir del mosaico final.')
    st.markdown('[Documentación Cloud Score+](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED)')
elif page=='Descarga de datos':
    st.markdown('Consulta las tablas completas que sustentan las series y los indicadores.')
    opts=['SERIE_'+level,'REF_'+level,'TASAS_'+level,'CONCORDANCIA_INAIGEM','QA_'+level,'CONTROL_BALANCE','META_MICRO','META_UH']
    name=st.selectbox('Tabla',opts)
    d=tb(name)
    st.dataframe(d,hide_index=True,use_container_width=True)
    dload(d,name+'.csv','Descargar tabla')
    st.caption('Las tasas almacenadas corresponden a 2016–2026. En el módulo de tasas se pueden seleccionar y descargar otros periodos.')
