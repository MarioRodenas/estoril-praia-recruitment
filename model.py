"""Position-aware player similarity. Raw rates are already per 90; percentage values are fractions."""
import numpy as np
import pandas as pd

LABELS = {'Goles':'Goals','Tiros totales':'Shots','Tiros a puerta':'Shots on target','Regates completados':'Successful dribbles','Regateos con éxito %':'Dribble success %','Goles esperados (xG)':'Expected goals (xG)','Entradas':'Tackles','Intercepciones':'Interceptions','Tiros bloqueados':'Blocked shots','Despejes':'Clearances','Regateado':'Dribbled past','Ocasiones claras creadas':'Big chances created','Pases totales':'Total passes','Pases precisos en el tercio final':'Accurate final-third passes','Asistencias':'Assists','Pases precisos %':'Pass accuracy %','Pases clave':'Key passes','Cruces precisos':'Accurate crosses','Pases precisos en campo rival':'Accurate opposition-half passes','Cruces precisos %':'Cross accuracy %','Paradas totales':'Saves','Paradas dentro del área':'Saves inside box','Porterías a cero':'Clean sheets rate','Salidas con éxito':'Successful rush-outs','Despejes por alto':'High claims','Tarjetas amarillas':'Yellow cards','Duelos aéreos ganados':'Aerial duels won','Posesiones perdidas':'Possession lost','Tarjetas rojas':'Red cards','Duelos aéreos ganados %':'Aerial duel success %','Faltas recibidas':'Fouls won','Duelos en el suelo (ganados)':'Ground duels won','Duelos totales ganados':'Total duels won','Faltas':'Fouls committed','Duelos en el suelo ganados %':'Ground duel success %','Duelos totales ganados %':'Total duel success %','Pérdidas':'Dispossessed','Goals Total':'Goals (total)','Minutes Total':'Minutes (total)','Appearances Total':'Appearances (total)','Assists Total':'Assists (total)'}
PERCENT=[x for x in LABELS if x.endswith('%')]
LOWER={'Regateado','Posesiones perdidas','Pérdidas','Faltas','Tarjetas amarillas','Tarjetas rojas'}
ROLES={'GK':'GK','CB':'CB','LB':'FB','RB':'FB','DM':'CM','CM':'CM','CAM':'AM','LW':'W','RW':'W','ML':'W','MR':'W','ST':'ST','SS':'ST'}
FEATURES={
'GK':['Paradas totales','Paradas dentro del área','Salidas con éxito','Despejes por alto','Pases totales','Pases precisos %','Pases precisos en campo rival'],
'CB':['Entradas','Intercepciones','Tiros bloqueados','Despejes','Duelos aéreos ganados','Duelos aéreos ganados %','Duelos en el suelo ganados %','Pases totales','Pases precisos %'],
'FB':['Entradas','Intercepciones','Duelos en el suelo ganados %','Regates completados','Pases precisos en el tercio final','Pases clave','Cruces precisos','Cruces precisos %'],
'CM':['Entradas','Intercepciones','Duelos en el suelo ganados %','Pases totales','Pases precisos %','Pases precisos en campo rival','Pases precisos en el tercio final','Pases clave','Regates completados'],
'AM':['Pases precisos en el tercio final','Pases clave','Ocasiones claras creadas','Asistencias','Regates completados','Tiros totales','Goles esperados (xG)'],
'W':['Regates completados','Regateos con éxito %','Tiros totales','Goles esperados (xG)','Pases clave','Ocasiones claras creadas','Cruces precisos','Asistencias'],
'ST':['Goles','Goles esperados (xG)','Tiros totales','Tiros a puerta','Duelos aéreos ganados','Duelos aéreos ganados %','Pases clave','Regates completados']}
WEIGHTS={'GK':{'Paradas totales':2,'Paradas dentro del área':1.5},'CB':{'Despejes':1.5,'Duelos aéreos ganados %':1.5,'Intercepciones':1.5},'FB':{'Cruces precisos':1.5,'Entradas':1.5},'CM':{'Pases totales':1.5,'Pases precisos en el tercio final':1.5},'AM':{'Pases clave':1.5,'Ocasiones claras creadas':1.5},'W':{'Regates completados':1.5,'Ocasiones claras creadas':1.5},'ST':{'Goles esperados (xG)':2,'Tiros a puerta':1.5}}

def role(p): return ROLES.get(str(p),str(p))
def features(p): return FEATURES.get(role(p),FEATURES['CM'])

def candidate_pool(market, max_age=22, min_minutes=450):
    return market[(market.Age<=max_age)&(market['Minutes Total']>=min_minutes)&(market.Club!='Estoril Praia')].copy()

def similarities(target,market,max_age=22,min_minutes=450,exact=False):
    pool=candidate_pool(market,max_age,min_minutes)
    pos=target['Specific Position']; group=role(pos)
    pool=pool[pool['Specific Position'].eq(pos) if exact else pool['Specific Position'].map(role).eq(group)].copy()
    pool=pool[~pool.Player.eq(target.Player)]
    cols=[m for m in features(pos) if m in pool and pd.notna(target[m])]
    if pool.empty or not cols: return pool.assign(Similarity=pd.Series(dtype=float)),[]
    # Scale on target + eligible candidates. Missing values are not interpreted as zero.
    pool=pool.dropna(subset=cols)
    if pool.empty: return pool.assign(Similarity=pd.Series(dtype=float)),[]
    matrix=pd.concat([pd.DataFrame([target[cols].to_dict()]),pool[cols]],ignore_index=True).astype(float)
    span=matrix.max()-matrix.min(); cols=span[span>1e-12].index.tolist()
    if not cols: return pool.iloc[:0].assign(Similarity=pd.Series(dtype=float)),[]
    # Weighted, range-normalized Euclidean proximity. 100 means identical on included metrics.
    # Euclidean is chosen instead of cosine to penalize magnitude differences as well as profile shape.
    scaled=(matrix[cols]-matrix[cols].min())/(matrix[cols].max()-matrix[cols].min())
    weights=np.array([WEIGHTS.get(group,{}).get(m,1.0) for m in cols])
    delta=scaled.iloc[1:].to_numpy()-scaled.iloc[0].to_numpy()
    distance=np.sqrt(np.average(delta**2,axis=1,weights=weights))
    pool['Similarity']=100*(1-distance)
    return pool.sort_values(['Similarity','Minutes Total','Player'],ascending=[False,False,True]).head(3),cols

def percentile(value,reference,metric):
    x=pd.to_numeric(reference[metric],errors='coerce').dropna()
    if pd.isna(value) or x.empty: return np.nan
    v=100*((x<value).sum()+0.5*(x==value).sum())/len(x)
    return 100-v if metric in LOWER else v

def show_value(v,m):
    if pd.isna(v):return '—'
    if m in PERCENT:return f'{v:.1%}'
    if m.endswith('Total'):return f'{v:.0f}'
    return f'{v:.2f}'
