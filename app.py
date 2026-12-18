from pathlib import Path
import base64, html
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from model import LABELS, PERCENT, LOWER, role, features, candidate_pool, similarities, percentile, show_value, WEIGHTS, FEATURES, ROLES

ROOT=Path(__file__).parent
st.set_page_config(page_title='Estoril Praia | U23 Recruitment Intelligence',
                   page_icon=str(ROOT/'assets/crest.png') if (ROOT/'assets/crest.png').is_file() else '⚽',
                   layout='wide', menu_items={'Get Help':None,'Report a bug':None,'About':None})
st.set_option('client.toolbarMode','minimal')
@st.cache_data
def load():
    return pd.read_csv(ROOT/'data/squad.csv'),pd.read_csv(ROOT/'data/market.csv')
S,M=load()
ACTIVE=S[S['Squad Status'].eq('In supplied snapshot')].copy()
# Keep both source files intact; suppress overlapping Estoril rows in combined comparison universe.
ALL=pd.concat([S,M[M.Club.ne('Estoril Praia')]],ignore_index=True)
ALL['Key']=ALL.Player+' · '+ALL.Club
@st.cache_data
def uri(path):
    p=ROOT/str(path)
    if not p.is_file():return ''
    return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()

def esc(x):return html.escape(str(x))
def photo(r,size=65):
    return f'<img src="{uri(r.Photo)}" style="width:{size}px;height:{size}px;object-fit:cover;border-radius:50%;border:2px solid #e8c839;background:#fff" alt="{esc(r.Player)}">'
def avatar(r):
    st.markdown(f'<div class="player-card">{photo(r)}<div><div class="kicker">{esc(r["Specific Position"])} · {int(r.Age)} YEARS</div><div class="player-name">{esc(r.Player)}</div><small>{esc(r.Club)} · {int(r["Minutes Total"]):,} min</small></div></div>',unsafe_allow_html=True)

def table(df,cols,extra=None):
    x=df[cols].copy(); config={}
    for c in cols:
        if c in PERCENT:
            x[c]=x[c]*100
            config[c]=st.column_config.NumberColumn(LABELS[c],format='%.2f%%')
        elif c in LABELS:
            config[c]=st.column_config.NumberColumn(LABELS[c],format='%d' if c.endswith('Total') else '%.2f')
        elif c=='Similarity':config[c]=st.column_config.NumberColumn('Similarity score / 100',format='%.1f')
        elif c=='Fit':config[c]=st.column_config.NumberColumn('Fit score / 100',format='%.1f')
    if extra:config.update(extra)
    st.dataframe(x,hide_index=True,use_container_width=True,column_config=config)

def radar(rows,metrics,reference):
    labels=[LABELS.get(m,m) for m in metrics];fig=go.Figure()
    for i,r in enumerate(rows):
        values=[percentile(r[m],reference,m) for m in metrics]
        fig.add_trace(go.Scatterpolar(r=values+[values[0]],theta=labels+[labels[0]],fill='toself',opacity=.78,name=r.Player,line={'color':['#F4D342','#5AB3FF','#5AE0C1','#ED86C4'][i%4],'width':2}))
    fig.update_layout(template='plotly_dark',paper_bgcolor='#111e31',polar={'bgcolor':'#101b2d','radialaxis':{'range':[0,100],'tickfont':{'size':10},'gridcolor':'#40516a'},'angularaxis':{'gridcolor':'#40516a'}},height=490,margin={'l':105,'r':105,'t':38,'b':70},legend={'orientation':'h','y':-0.18})
    st.plotly_chart(fig,use_container_width=True)

def pick_squad(key):
    import unicodedata
    def norm(value):
        return ''.join(ch for ch in unicodedata.normalize('NFKD',str(value).casefold()) if not unicodedata.combining(ch))
    mode=st.segmented_control('Search method',['Position','Player name'],default='Position',key=key+'_mode')
    left,right=st.columns([1,2])
    if mode=='Player name':
        query=left.text_input('Search Estoril player',placeholder='Type a player name…',key=key+'_query').strip()
        if not query:
            st.caption('Enter the name of an Estoril reference player.')
            return None
        pool=S[S.Player.map(norm).str.contains(norm(query),regex=False)]
    else:
        pos=left.selectbox('Position',['All positions']+ordered_positions(S['Specific Position'].unique()),key=key+'_position')
        pool=S if pos=='All positions' else S[S['Specific Position'].eq(pos)]
    if pool.empty:
        st.info('No Estoril players match your search.')
        return None
    names=pool.Player.tolist()
    name=right.selectbox('Estoril reference player',names,key=key+'_player_'+str(mode),placeholder='Select a player')
    return pool[pool.Player.eq(name)].iloc[0] if name in names else None

# Football order: from the goal to the attack, left to right.
POSITION_ORDER = ('GK','LB','CB','RB','DM','CM','CAM','LW','RW','ST')
ROLE_GROUP_ORDER = ('GK','FB','CB','CM','AM','W','ST')

def ordered_positions(values):
    order = {p:i*10 for i,p in enumerate(POSITION_ORDER)}
    order.update({'LWB':11,'LCB':21,'RCB':22,'RWB':31,'CDM':40,'AM':60,'ML':71,'LM':71,'MR':81,'RM':81,'SS':89,'CF':90})
    return sorted({str(v) for v in values if pd.notna(v)},key=lambda v:(order.get(v,999),v))

def ordered_groups(values):
    return sorted(set(values),key=lambda v:(ROLE_GROUP_ORDER.index(v) if v in ROLE_GROUP_ORDER else 999,str(v)))

SQUAD_METRIC_GROUPS = {
    'Attacking': ['Goals Total','Goles','Goles esperados (xG)','Tiros totales','Tiros a puerta','Regates completados','Regateos con éxito %'],
    'Defending': ['Entradas','Intercepciones','Tiros bloqueados','Despejes','Regateado','Duelos aéreos ganados','Duelos aéreos ganados %','Duelos en el suelo (ganados)','Duelos en el suelo ganados %','Duelos totales ganados','Duelos totales ganados %'],
    'Creation & distribution': ['Assists Total','Asistencias','Ocasiones claras creadas','Pases clave','Pases totales','Pases precisos %','Pases precisos en el tercio final','Pases precisos en campo rival','Cruces precisos','Cruces precisos %'],
    'Other & discipline': ['Minutes Total','Appearances Total','Faltas recibidas','Faltas','Posesiones perdidas','Pérdidas','Tarjetas amarillas','Tarjetas rojas'],
    'Goalkeeping': ['Paradas totales','Paradas dentro del área','Porterías a cero','Salidas con éxito','Despejes por alto'],
}

def squad_metric_label(m):
    label = LABELS.get(m,m)
    return label if m in PERCENT or m.endswith('Total') else label + ' / 90'

def squad_rank(df,metric):
    # Rankings display the highest recorded value, or lowest for adverse events.
    cols=list(dict.fromkeys([metric,'Minutes Total','Player']))
    asc=[(c in LOWER) if c==metric else c=='Player' for c in cols]
    return df.dropna(subset=[metric]).sort_values(cols,ascending=asc)

def squad_leader_card(r, metric, label):
    return f'<div class="sq-leader"><div class="sq-leader-label">{esc(label)}</div><div class="sq-leader-body">{photo(r,46)}<div class="sq-leader-name">{esc(r.Player)}<small>{esc(r["Specific Position"])}</small></div><div class="sq-leader-value">{show_value(r[metric],metric)}</div></div></div>'

def filters(prefix,exclude=True):
    a,b,c=st.columns([1,1,1.5]);age=a.slider('Maximum age',18,23,22,key=prefix+'age');mins=b.slider('Minimum total minutes',0,1200,450,50,key=prefix+'mins');positions=c.multiselect('Specific position',ordered_positions(M['Specific Position'].unique()),key=prefix+'pos'); d,e=st.columns([2,1]); clubs=d.multiselect('Clubs',sorted(M.Club.unique()),key=prefix+'clubs');query=e.text_input('Search player',key=prefix+'query');
    f=M[(M.Age<=age)&(M['Minutes Total']>=mins)].copy()
    if exclude:f=f[f.Club.ne('Estoril Praia')]
    if positions:f=f[f['Specific Position'].isin(positions)]
    if clubs:f=f[f.Club.isin(clubs)]
    if query:f=f[f.Player.str.contains(query,case=False,regex=False)]
    return f

st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Barlow:wght@400;500;600;700&display=swap');
html,body,.stApp{font-family:Barlow,sans-serif} .block-container{max-width:1220px;padding-top:1.6rem!important} [data-testid="stAppViewContainer"],header[data-testid="stHeader"]{background:#0b1424} h1,h2,h3{font-family:'Barlow Condensed',sans-serif!important} [data-testid="stMetric"]{background:#111e31;border:1px solid #293b53;padding:16px;border-radius:12px;min-height:105px} [data-testid="stMetricLabel"]{text-transform:uppercase;letter-spacing:1px;color:#a8b9ce} [data-testid="stMetricValue"]{font-family:'Barlow Condensed',sans-serif;font-weight:800} .topbar{display:flex;justify-content:space-between;border-bottom:1px solid #314560;padding:8px 0;margin-bottom:16px;color:#a8b9ce;font-size:12px;letter-spacing:.5px;flex-wrap:wrap;gap:8px}.hero{background:linear-gradient(112deg,#183a72,#111e32 75%);border:1px solid #395582;border-radius:16px;padding:27px 30px;display:flex;align-items:center;gap:25px;min-height:200px;border-left:5px solid #f4d342}.kicker{color:#f4d342;font-size:12px;font-weight:700;letter-spacing:1.3px}.hero-title{font:800 clamp(36px,5vw,65px)/1.08 'Barlow Condensed',sans-serif;color:white;margin:10px 0}.subtitle{font-size:17px;color:#cbd9ed}.hero img{width:105px;height:135px;object-fit:contain;background:#fff;padding:6px;border-radius:10px}.player-card{display:flex;align-items:center;gap:14px;background:#111e31;border:1px solid #293b53;border-radius:12px;padding:15px;margin:6px 0 15px}.player-name{font:700 25px 'Barlow Condensed',sans-serif;color:#fff}.player-card small{color:#b4c6df}.pitch{background:repeating-linear-gradient(0deg,#184937 0px,#184937 52px,#1c503b 52px,#1c503b 104px);border:2px solid #7fa897;border-radius:10px;padding:16px 5px;min-height:525px;display:flex;flex-direction:column;justify-content:space-around;gap:15px}.pitch-row{display:flex;justify-content:space-around;gap:5px}.pitch-player{text-align:center;background:#101b2d;border:1px solid #6b859e;border-radius:8px;padding:8px 5px;width:23%;min-width:0;font:700 15px 'Barlow Condensed',sans-serif;overflow-wrap:anywhere;color:white}.pitch-player small{color:#f4d342;display:block;font:600 10px Barlow,sans-serif}.score{font:800 38px 'Barlow Condensed',sans-serif;color:#f4d342}.section-note{border-left:3px solid #f4d342;padding:12px 18px;background:#142236;border-radius:7px}.tag{display:inline-block;border:1px solid #6784a4;border-radius:6px;padding:4px 9px;margin:10px 5px 0 0;color:#dce7f8;font-size:12px}@media(max-width:700px){.hero{padding:18px;gap:12px}.hero img{width:70px;height:96px}.pitch-player{font-size:12px}}
</style>''',unsafe_allow_html=True)
# Casa Pia-inspired cover: use local, replaceable assets and keep English UI.
st.markdown("""<style>
.block-container{max-width:1220px;padding-top:4.2rem!important;padding-bottom:2rem}
[data-testid="stAppViewContainer"],header[data-testid="stHeader"]{background:#0b1424!important}
header[data-testid="stHeader"]{height:2.5rem}
[data-testid="stMetric"]{min-height:110px}
[data-testid="stMetricValue"]{font-size:25px!important;white-space:normal!important;overflow-wrap:anywhere;line-height:1.15}
[data-testid="stMetricValue"]>div{white-space:normal!important;overflow-wrap:anywhere;text-overflow:clip!important}
.est-top{display:flex;align-items:center;min-height:39px;border-bottom:1px solid #2b3d53;color:#b9d1ed;font-size:11px;white-space:normal;line-height:1.4}
.est-top strong{color:#fff;font-size:11px;letter-spacing:.35px}
.est-top:has(strong){justify-content:flex-end}
.est-crest{display:flex;align-items:center;justify-content:center;min-height:260px}
.est-crest-frame{width:190px;height:190px;display:flex;align-items:center;justify-content:center;background:#080e18;border:1px solid #17283c;border-radius:12px;padding:13px}
.est-crest-frame img{width:100%;height:100%;object-fit:contain}
.est-hero{box-sizing:border-box;background:linear-gradient(110deg,#162b43,#101c30);border:1px solid #2b3d53;border-radius:16px;padding:26px 30px;min-height:260px;display:flex;align-items:center;justify-content:space-between;gap:20px}
.est-hero-copy{min-width:0;flex:1}
.est-eyebrow{font-size:12px;letter-spacing:1.7px;font-weight:800;color:#f4d342;margin-bottom:20px}
.est-name{font-family:'Barlow Condensed',sans-serif;font-weight:800;font-size:55px;line-height:1.05;color:#fff;margin:0 0 16px}
.est-subtitle{font-size:14px;color:#d6e4f5;margin-bottom:18px}
.est-tags{display:flex;flex-wrap:wrap;gap:7px}
.est-tags span{font-size:12px;padding:8px 10px;border:1px solid #38516b;border-radius:7px;color:#dbe7f5}
.est-kits{display:flex;gap:12px;align-items:flex-end;flex-shrink:0}
.est-kit{width:112px;text-align:center;font-size:11px;color:#bdcce0}
.est-kit img{height:128px;width:100%;object-fit:contain;background:#e8e9ea;border-radius:8px;padding:3px}
.est-kit .est-kit-label{padding-top:5px}
.est-kit-placeholder{height:128px;border:1px dashed #43566e;border-radius:8px;background:#122137;display:flex;align-items:center;justify-content:center;color:#8da4bd;font-size:11px;padding:8px;text-align:center;line-height:1.4}
.est-comp{display:flex;align-items:center;gap:14px;padding:13px;border:1px solid #2c3b52;border-radius:11px;margin:0 0 12px;background:#101b2d;min-height:105px}
.est-comp img{width:82px;height:76px;object-fit:contain;border-radius:8px;background:#fff;padding:5px;flex-shrink:0}
.est-comp strong{font-size:14px;color:white}.est-comp small{font-size:12px;color:#afc2db}
.est-objective{border-left:3px solid #f4d342;background:#132239;border-radius:8px;padding:20px 23px;font-size:13px;line-height:1.7;margin-top:8px}
.est-stadium-placeholder{aspect-ratio:16/10;width:100%;border:1px dashed #43566e;border-radius:10px;background:linear-gradient(145deg,#17283c,#101b2d);display:flex;flex-direction:column;align-items:center;justify-content:center;color:#a8b9ce;text-align:center;padding:22px;gap:6px}
.est-stadium-placeholder strong{font-family:'Barlow Condensed',sans-serif;font-size:23px;color:#e3edf8}
.est-stadium-image{display:block;width:100%;max-height:420px;object-fit:cover;border-radius:10px}
/* Native Streamlit tabs, as in the original Casa Pia project. */
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:20px!important;border-bottom:1px solid #2b3d53;padding:0!important}
[data-testid="stTabs"] button[role="tab"]{font-size:13px!important;font-weight:600!important;padding:12px 0!important;white-space:nowrap;color:#c3d0e0!important}
[data-testid="stTabs"] button[aria-selected="true"], [data-testid="stTabs"] button[aria-selected="true"] p{color:#f4d342!important}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:#f4d342!important;height:3px!important}
[data-testid="stTabs"] [data-baseweb="tab-border"]{background:#2b3d53!important}
@media(max-width:850px){.est-hero{flex-wrap:wrap;padding:20px}.est-name{font-size:40px}.est-kit{width:90px}.est-kit img,.est-kit-placeholder{height:105px}.est-crest{min-height:190px}.est-crest-frame{width:150px;height:150px}.est-top{font-size:10px}.block-container{padding-top:3.5rem!important}}
</style>""",unsafe_allow_html=True)

# Presentation-only refinement. All analysis widgets and their values are unchanged.
st.markdown("""<style>
:root {--est-bg:#0b1424;--est-surface:#111e31;--est-line:#2b3d53;--est-accent:#f4d342;}
/* Keep the application header/status area available; remove development chrome. */
[data-testid="stDecoration"], [data-testid="stAppDeployButton"], #MainMenu,
[data-testid="stMainMenu"] {display:none!important;}
header[data-testid="stHeader"] {background:transparent!important;box-shadow:none!important;pointer-events:none;}
header[data-testid="stHeader"] [data-testid="stStatusWidget"] {pointer-events:auto;}
.block-container {padding-top:2rem!important;}
/* Restrained editorial navigation, preserving the existing yellow active line. */
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:clamp(15px,2.1vw,30px)!important;}
[data-testid="stTabs"] button[role="tab"] {letter-spacing:.15px;transition:color .15s ease;}
[data-testid="stTabs"] button[role="tab"]:hover {color:#fff!important;}
[data-testid="stTabs"] button[role="tab"]:focus-visible {outline:2px solid var(--est-accent);outline-offset:2px;}
/* Consistent control surfaces, without changing widget sizes or behaviour. */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="input"] {
  border-radius:8px!important;background:var(--est-surface)!important;
  border-color:var(--est-line)!important;transition:border-color .15s ease;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div:hover,
[data-testid="stTextInput"] [data-baseweb="input"]:hover {border-color:#617b9d!important;}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div:focus-within,
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within {border-color:var(--est-accent)!important;}
[data-testid="stSlider"] [role="slider"] {box-shadow:0 0 0 2px var(--est-bg);}
[data-testid="stSlider"] [role="slider"]:focus-visible {outline:2px solid #fff;outline-offset:3px;}
[data-testid="stWidgetLabel"] p {font-weight:600;letter-spacing:.1px;}
[data-testid="stExpander"] details {border-radius:9px;border-color:var(--est-line);}
[data-testid="stDataFrame"] {border-radius:9px;}
[data-testid="stDownloadButton"] button, [data-testid="stButton"] button {border-radius:8px;border-color:var(--est-line);}
[data-testid="stDownloadButton"] button:hover, [data-testid="stButton"] button:hover {border-color:var(--est-accent);}
/* Keep scrolling discoverable, including in wide data tables. */
* {scrollbar-width:thin;scrollbar-color:#50647e #101b2d;}
::-webkit-scrollbar {width:9px;height:9px;}
::-webkit-scrollbar-track {background:#101b2d;}
::-webkit-scrollbar-thumb {background:#50647e;border:2px solid #101b2d;border-radius:8px;}
::-webkit-scrollbar-thumb:hover {background:#7890ad;}
@media (max-width:850px) {.block-container {padding-top:1.75rem!important;}}
</style>""",unsafe_allow_html=True)

COVER_IMAGES = {'home_kit.png': 'https://www.footballkitarchive.com/cdn/2026/07/27/py3oGfpVLgrGkD2-small/camiseta-local-estoril-praia-2026-27.jpg', 'away_kit.png': 'https://www.footballkitarchive.com/cdn/2026/07/25/hoQlx0nOyB2O69G-small/camiseta-visitante-estoril-praia-2026-27.jpg', 'stadium.png': 'https://estorilpraia.pt/images/news/hi23ha20r8gksgs4sw.jpg'}

def cover_image(file):
    return uri("assets/"+file) or COVER_IMAGES.get(file, "")

# Retrieve kit images on the computer running Streamlit, not in the visitor's browser.
KIT_PAGES={
    'home_kit.png': 'https://www.footballkitarchive.com/gd-estoril-praia-2026-27-home-kit-497671/',
    'away_kit.png': 'https://www.footballkitarchive.com/gd-estoril-praia-2026-27-away-kit-499560/',
}
KIT_OFFICIAL={
    'home_kit.png': 'https://www.estorilpraia.pt/blog/o-sol-da-vida-e-traz-a-cor-para-a-nova-pele-de-2026-27',
    'away_kit.png': 'https://estorilpraia.pt/blog/marginal-por-natureza-camisola-alternativa-do-estoril-praia-nasce-da-estrada-nacional-6-a-marginal',
}

def _get_kit(file):
    from urllib.request import Request, urlopen
    from urllib.parse import urljoin
    from html.parser import HTMLParser
    from io import BytesIO
    from PIL import Image
    import time
    target=ROOT/'assets'/file
    if target.is_file():
        try:
            with Image.open(target) as im: im.verify()
            return 'data:image/png;base64,'+base64.b64encode(target.read_bytes()).decode()
        except Exception: pass
    deadline=time.monotonic()+7
    def fetch(url,referer):
        remaining=deadline-time.monotonic()
        if remaining<=0: raise TimeoutError('kit download deadline')
        req=Request(url,headers={'User-Agent':'Mozilla/5.0','Referer':referer,'Accept':'image/avif,image/webp,image/png,image/jpeg,text/html,*/*'})
        with urlopen(req,timeout=min(3,remaining)) as res: return res.read(8_000_001)
    def save(raw):
        if len(raw)>8_000_000: return ''
        with Image.open(BytesIO(raw)) as im:
            im=im.convert('RGB')
            if min(im.size)<100: return ''
            im.thumbnail((720,720))
            buf=BytesIO(); im.save(buf,format='PNG'); data=buf.getvalue()
        try:
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)
        except OSError: pass
        return 'data:image/png;base64,'+base64.b64encode(data).decode()
    urls=[(COVER_IMAGES[file],KIT_PAGES[file])]
    if file=='home_kit.png': urls.append(('https://estorilpraia.pt/images/products/camisola-principal_compressed.jpg',KIT_OFFICIAL[file]))
    for url,referer in urls:
        try:
            result=save(fetch(url,referer))
            if result: return result
        except Exception: pass
    class Meta(HTMLParser):
        def __init__(self): super().__init__();self.images=[]
        def handle_starttag(self,tag,attrs):
            d=dict(attrs)
            if tag=='meta' and (d.get('property') in ('og:image','og:image:secure_url') or d.get('name')=='twitter:image') and d.get('content'):
                self.images.append(d['content'])
    for page in [KIT_PAGES[file],KIT_OFFICIAL[file]]:
        try:
            parser=Meta();parser.feed(fetch(page,page).decode('utf-8',errors='ignore'))
            for path in parser.images[:2]:
                url=urljoin(page,path)
                if 'logo' in url.lower() or 'default' in url.lower() or not url.startswith('https://'): continue
                result=save(fetch(url,page))
                if result: return result
        except Exception: pass
    return ''

@st.cache_data(show_spinner=False,ttl=3600)
def kit_images():
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as executor:
        return dict(zip(KIT_PAGES,executor.map(_get_kit,KIT_PAGES)))

def kit_illustration(home):
    # Deliberately schematic; never represented as an official photograph.
    body='#f9cf3f' if home else 'url(#grad)'
    trim='#0756a3' if home else '#202d38'
    path='M65 20 L35 35 L8 76 L42 94 L54 76 L52 171 L148 171 L146 76 L158 94 L192 76 L165 35 L135 20 Q100 39 65 20Z'
    stripe=''.join(f'<path d="M{x} 25V171" stroke="#fff" stroke-opacity=".36" stroke-width="1.3"/>' for x in range(64,145,13)) if home else '<path d="M38 104 Q100 70 160 110 T210 150" fill="none" stroke="#c6d9d4" stroke-width="3" opacity=".55"/>'
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><defs><linearGradient id="grad" x2="0" y2="1"><stop stop-color="#45a8a0"/><stop offset="1" stop-color="#273c48"/></linearGradient><clipPath id="shirt"><path d="{path}"/></clipPath></defs><rect width="200" height="200" rx="8" fill="#f2f4f6"/><path d="{path}" fill="{body}" stroke="#344050" stroke-width="2"/><g clip-path="url(#shirt)">{stripe}<path d="M63 17 Q100 59 137 17 M11 73 L44 91 M156 91 L189 73" fill="none" stroke="{trim}" stroke-width="8"/></g><text x="100" y="191" text-anchor="middle" font-size="10" fill="#475569" font-family="Arial">Illustration</text></svg>'
    return 'data:image/svg+xml;base64,'+base64.b64encode(svg.encode()).decode()

def kit_card(file,label):
    local=ROOT/'assets'/file
    src=uri('assets/'+file) if local.is_file() else kit_images().get(file,'')
    src=src or kit_illustration(file=='home_kit.png')
    visual=f'<a href="{KIT_OFFICIAL[file]}" target="_blank" rel="noopener" title="Official kit release"><img src="{src}" alt="{esc(label)}"></a>'
    return f'<div class="est-kit">{visual}<div class="est-kit-label">{esc(label)}</div></div>'

top_left,top_name=st.columns([5,2.15],gap='small',vertical_alignment='center')
with top_left:
    st.markdown('<div class="est-top">DATA SCOUT / RECRUITMENT ANALYST · APPLICATION PORTFOLIO</div>',unsafe_allow_html=True)
with top_name:
    st.markdown('<div class="est-top"><strong>MARIO RODENAS SISTANÉ</strong></div>',unsafe_allow_html=True)
head_left,head_right=st.columns([1,3],vertical_alignment='center',gap='large')
with head_left:
    st.markdown(f'<div class="est-crest"><div class="est-crest-frame"><img src="{uri("assets/crest.png")}" alt="Estoril Praia crest"></div></div>',unsafe_allow_html=True)
with head_right:
    kits=kit_card('home_kit.png','Home Kit')+kit_card('away_kit.png','Away Kit')
    st.markdown(f'<div class="est-hero"><div class="est-hero-copy"><div class="est-eyebrow">RECRUITMENT INTELLIGENCE · INDEPENDENT PORTFOLIO</div><div class="est-name">ESTORIL PRAIA</div><div class="est-subtitle">Grupo Desportivo Estoril Praia · Estoril, Portugal</div><div class="est-tags"><span>Portugal</span><span>Founded 1939</span><span>2026/27</span></div></div><div class="est-kits">{kits}</div></div>',unsafe_allow_html=True)
tabs=st.tabs(['Club Overview','Squad Analysis','League Leaders','Market Scouting','Player Comparison','Player Similarity'])

with tabs[0]:
    st.subheader('Club Overview')
    st.caption('Grupo Desportivo Estoril Praia · Estoril, Portugal · 2026/27')
    for c,(label,value) in zip(st.columns(4),[('Founded','1939'),('Location','Estoril, Portugal'),('Division','Liga Portugal Betclic'),('Home ground','Estádio António Coimbra da Mota')]):
        c.metric(label,value)
    l,r=st.columns([1,1],gap='large')
    with l:
        st.markdown('#### Official competitions · 2026/27')
        st.markdown(f'<div class="est-comp"><img src="{uri("assets/liga_portugal.png")}" alt="Liga Portugal Betclic"><div><strong>Liga Portugal Betclic</strong><div><small>Portuguese top division</small></div><a href="https://www.ligaportugal.pt/equipa/176/estoril-praia" target="_blank" rel="noopener">Official source ↗</a></div></div>',unsafe_allow_html=True)
        st.markdown(f'<div class="est-comp"><img src="{uri("assets/taca_portugal.png")}" alt="Taça de Portugal"><div><strong>Taça de Portugal</strong><div><small>Portuguese domestic cup</small></div></div></div>',unsafe_allow_html=True)
    with r:
        st.markdown('#### Home stadium')
        stadium=cover_image('stadium.png')
        if stadium:
            st.markdown(f'<img class="est-stadium-image" src="{stadium}" alt="Estádio António Coimbra da Mota">',unsafe_allow_html=True)
        else:
            st.markdown('<div class="est-stadium-placeholder"><strong>Estádio António Coimbra da Mota</strong><span>Stadium photograph pending</span></div>',unsafe_allow_html=True)
        st.markdown('**Estádio António Coimbra da Mota** · Estoril, Cascais, Portugal')
        st.caption('Stadium photo: Estoril Praia official website.')
        st.markdown('[Official Liga Portugal club profile](https://www.ligaportugal.pt/equipa/176/estoril-praia)')
    st.markdown('<div class="est-objective"><strong>Project objective</strong><div>An independent, data-informed recruitment workflow to assess the first-team squad, screen young talent in Portugal, compare players and identify statistically similar profiles for further scouting.</div></div>',unsafe_allow_html=True)
    st.caption('Kit sources: Football Kit Archive and Estoril Praia official website (2026/27). If a kit photograph cannot be retrieved, a labelled illustration is shown; click the kit to open its official release. Stadium image: Estoril Praia official website.')
    st.caption('Independent application portfolio · Not an official club product. Statistical data: supplied SofaScore season snapshot, not live. Strict U23 filters default to age ≤22.')

with tabs[1]:
    st.markdown("""<style>
    .sq-panel{background:#111e31;border:1px solid #293b53;border-radius:12px;padding:17px 19px;margin-bottom:12px}
    .sq-panel-title{font:700 23px 'Barlow Condensed',sans-serif;color:#fff;margin-bottom:5px}
    .sq-muted{color:#a8b9ce;font-size:12px;line-height:1.45}
    .sq-line{display:flex;align-items:center;justify-content:space-between;font-size:14px;color:#dce7f5;margin-top:18px}
    .sq-line b{color:#f4d342;font-variant-numeric:tabular-nums}
    .sq-bar{height:6px;border-radius:10px;background:#23364d;margin-top:7px;overflow:hidden}
    .sq-bar i{display:block;height:100%;border-radius:10px;background:linear-gradient(90deg,#467cc0,#f4d342)}
    .sq-summary{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:16px}
    .sq-summary>div{border:1px solid #293b53;border-radius:9px;padding:12px;background:#0d192a}
    .sq-summary small{display:block;font-size:11px;color:#a8b9ce;text-transform:uppercase;letter-spacing:.65px}
    .sq-summary strong{font:800 28px 'Barlow Condensed',sans-serif;color:#fff}
    .sq-leader-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px;margin:6px 0 18px}
    .sq-leader{background:#111e31;border:1px solid #293b53;border-radius:12px;padding:16px;min-height:108px;box-sizing:border-box}
    .sq-leader-label{font-size:11px;font-weight:600;letter-spacing:1px;text-transform:uppercase;color:#b1c6df;margin-bottom:14px}
    .sq-leader-body{display:flex;align-items:center;gap:11px}.sq-leader-body img{flex-shrink:0}
    .sq-leader-name{font:700 21px/1.1 'Barlow Condensed',sans-serif;color:#fff;flex:1;min-width:0;overflow-wrap:anywhere}
    .sq-leader-name small{display:block;font:500 11px Barlow,sans-serif;color:#a8b9ce;margin-top:4px}
    .sq-leader-value{font:800 30px 'Barlow Condensed',sans-serif;color:#f4d342;white-space:nowrap}
    .sq-rank{display:grid;grid-template-columns:34px 38px minmax(0,1fr) 64px 78px 90px;gap:11px;align-items:center;padding:9px 14px;border:1px solid #293b53;border-radius:9px;margin:5px 0;background:#111e31;color:#dce7f5;font-size:14px}
    .sq-rank.first{border-color:#a78f43;background:#18263a}.sq-rank strong{color:#f4d342;font-variant-numeric:tabular-nums;text-align:right}.sq-rank .sq-rankno{color:#a8b9ce;font-weight:700}.sq-rank .sq-rankname{font-weight:600;color:#fff;overflow-wrap:anywhere}.sq-rank .sq-rankmeta{color:#a8b9ce;text-align:right;font-size:12px}
    .sq-rank-head{display:grid;grid-template-columns:34px 38px minmax(0,1fr) 64px 78px 90px;gap:11px;padding:4px 14px;color:#8da4bd;font-size:11px;text-transform:uppercase;letter-spacing:.5px}.sq-rank-head span:nth-child(n+4){text-align:right}
    @media(max-width:850px){.sq-leader-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.sq-rank,.sq-rank-head{grid-template-columns:24px 30px minmax(0,1fr) 40px 50px 60px;gap:6px;padding:8px}.sq-leader-name{font-size:18px}.sq-leader-value{font-size:25px}}
    @media(max-width:520px){.sq-leader-grid{grid-template-columns:1fr}.sq-rank,.sq-rank-head{grid-template-columns:22px 30px minmax(0,1fr) 34px 48px 50px;font-size:12px;gap:4px}}
    </style>""",unsafe_allow_html=True)
    st.header('Squad Analysis')
    st.caption('Estoril Praia · Liga Portugal Betclic · 2026/27 · Supplied statistical snapshot')
    for c,(label,v) in zip(st.columns(4),[('Players',len(S)),('Mean age',round(S.Age.mean(),1)),('Player goals',int(S['Goals Total'].sum())),('Player assists',int(S['Assists Total'].sum()))]):c.metric(label,v)
    left,right=st.columns([1.13,1],gap='large')
    with left:
        st.subheader('Illustrative XI · 4-2-3-1')
        st.caption('Selected by minutes and listed role; not a verified match lineup.')
        used=set(); lines=[['ST'],['LW','CAM','RW'],['DM','CM'],['LB','CB','CB','RB'],['GK']]; result=[]
        for line in lines:
            cards=[]
            for p in line:
                pool=ACTIVE[~ACTIVE.Player.isin(used)&ACTIVE['Specific Position'].eq(p)].sort_values('Minutes Total',ascending=False)
                if pool.empty:pool=ACTIVE[~ACTIVE.Player.isin(used)&ACTIVE['Specific Position'].map(role).eq(role(p))].sort_values('Minutes Total',ascending=False)
                if pool.empty:cards.append(f'<div class="pitch-player"><small>{p}</small>—</div>');continue
                x=pool.iloc[0];used.add(x.Player);cards.append(f'<div class="pitch-player">{photo(x,42)}<small>{p}</small>{esc(x.Player)}<small>{int(x["Minutes Total"])} min</small></div>')
            result.append('<div class="pitch-row">'+''.join(cards)+'</div>')
        st.markdown('<div class="pitch">'+''.join(result)+'</div>',unsafe_allow_html=True)
    with right:
        st.subheader('Squad structure')
        st.caption('Recorded active-squad distribution by broad position.')
        bands=[]
        for group,label in [('GK','Goalkeepers'),('DEF','Defenders'),('MID','Midfielders'),('FWD','Forwards')]:
            count=int(ACTIVE.Position.eq(group).sum())
            share=100*count/max(len(ACTIVE),1)
            bands.append(f'<div class="sq-line"><span>{label}</span><b>{count}</b></div><div class="sq-bar"><i style="width:{share:.2f}%"></i></div>')
        st.markdown('<div class="sq-panel"><div class="sq-panel-title">First-team composition</div><div class="sq-muted">'+str(len(ACTIVE))+' players marked in the supplied squad snapshot</div>'+''.join(bands)+f'<div class="sq-summary"><div><small>Mean age</small><strong>{ACTIVE.Age.mean():.1f}</strong></div><div><small>Under 23</small><strong>{int(ACTIVE.Age.lt(23).sum())}</strong></div></div></div>',unsafe_allow_html=True)
        st.caption('Two historical records marked as transferred or loaned out are excluded from the XI and active-squad composition. They remain available below.')
    st.markdown('### First-team squad')
    filter_col,scope_col=st.columns([2,1])
    p=filter_col.selectbox('Filter by role',['All']+ordered_positions(S['Specific Position'].unique()),key='sq_role')
    scope=scope_col.selectbox('Squad scope',['Active snapshot','All recorded players'],key='sq_scope')
    f=S.copy() if scope=='All recorded players' else ACTIVE.copy()
    if p!='All': f=f[f['Specific Position'].eq(p)].copy()
    positions=ordered_positions(f['Specific Position'].unique())
    f=f.assign(_role=f['Specific Position'].map({v:i for i,v in enumerate(positions)})).sort_values(['_role','Minutes Total'],ascending=[True,False])
    table(f,['Player','Age','Specific Position','Minutes Total','Appearances Total','Goals Total','Assists Total','Squad Status'])
    st.caption(f'{len(f)} players shown · Ordered by role, then minutes played.')
    st.divider()
    st.subheader('Squad Leaders')
    st.caption('Active squad snapshot. Season totals for goals, assists and minutes; per-90 leaders require at least 300 total minutes.')
    defs=[('Goals Total','Top scorer'),('Assists Total','Top assist provider'),('Minutes Total','Most played'),('Tiros totales','Most shots / 90'),('Pases clave','Most key passes / 90'),('Duelos totales ganados','Most duels won / 90')]
    cards=[]
    for metric,label in defs:
        leader_pool=ACTIVE if metric.endswith('Total') else ACTIVE[ACTIVE['Minutes Total'].ge(300)]
        ranked=squad_rank(leader_pool,metric)
        if not ranked.empty: cards.append(squad_leader_card(ranked.iloc[0],metric,label))
    st.markdown('<div class="sq-leader-grid">'+''.join(cards)+'</div>',unsafe_allow_html=True)
    st.subheader('Explore Squad Leaders')
    cat_col,metric_col,n_col=st.columns([1.25,2,1])
    category=cat_col.selectbox('Metric category',list(SQUAD_METRIC_GROUPS),key='sq_metric_category')
    metric=metric_col.selectbox('Metric',SQUAD_METRIC_GROUPS[category],format_func=squad_metric_label,key='sq_metric_'+category)
    n=n_col.selectbox('Show',[5,10,15],format_func=lambda x:f'Top {x}',key='sq_top_n')
    min_minutes=st.select_slider('Minimum total minutes',options=[0,90,180,300,450,600,900],value=300,key='sq_rank_min')
    pool=ACTIVE[ACTIVE['Minutes Total'].ge(min_minutes)].copy()
    if category=='Goalkeeping':pool=pool[pool['Specific Position'].eq('GK')]
    ranked=squad_rank(pool,metric).head(n)
    st.caption(f'{squad_metric_label(metric)} · Active squad · {len(ranked)} of {len(pool)} eligible players'+(' · Lowest values first' if metric in LOWER else ' · Highest values first')+(' · Goalkeepers only' if category=='Goalkeeping' else '')+'.')
    if ranked.empty: st.info('No players match the selected metric and minutes filter.')
    else:
        st.markdown(squad_leader_card(ranked.iloc[0],metric,squad_metric_label(metric)+' · #1'),unsafe_allow_html=True)
        rows=['<div class="sq-rank-head"><span>#</span><span></span><span>Player</span><span>Role</span><span>Minutes</span><span>Value</span></div>']
        for i,(_,r) in enumerate(ranked.iterrows(),1):
            rows.append(f'<div class="sq-rank{" first" if i==1 else ""}"><span class="sq-rankno">{i:02d}</span>{photo(r,32)}<span class="sq-rankname">{esc(r.Player)}</span><span class="sq-rankmeta">{esc(r["Specific Position"])}</span><span class="sq-rankmeta">{int(r["Minutes Total"]):,}</span><strong>{show_value(r[metric],metric)}</strong></div>')
        st.markdown(''.join(rows),unsafe_allow_html=True)
    st.divider()
    st.subheader('Squad profile')
    g=S.groupby('Position').agg(Players=('Player','size'),Mean_age=('Age','mean'),Minutes=('Minutes Total','sum')).reindex(['GK','DEF','MID','FWD']).dropna(how='all')
    g['Mean_age']=g['Mean_age'].round(1)
    st.dataframe(g,use_container_width=True)
    st.caption('Team-level standings and opponent results are not part of the supplied dataset; no league position or team goals conceded is inferred from individual records.')

with tabs[2]:
    st.header('U23 League Leaders')
    st.caption('Rankings cover the supplied young-player sample only, not the complete league.')
    age_col,mins_col,pos_col=st.columns([0.85,1.35,2.1],gap='medium')
    age=age_col.slider('Maximum age',18,23,22,key='leadersage')
    mins=mins_col.slider('Minimum total minutes',0,1300,450,50,key='leadersmins')
    positions=pos_col.multiselect('Specific position',ordered_positions(M['Specific Position'].unique()),key='leaderspos')
    club_col,search_col=st.columns([2,1],gap='medium')
    clubs=club_col.multiselect('Clubs',sorted(M.Club.unique()),key='leadersclubs')
    query=search_col.text_input('Search player',key='leadersquery')
    f=M[(M.Age<=age)&(M['Minutes Total']>=mins)].copy()
    if positions:f=f[f['Specific Position'].isin(positions)]
    if clubs:f=f[f.Club.isin(clubs)]
    if query:f=f[f.Player.str.contains(query,case=False,regex=False)]
    cat_col,metric_col,top_col=st.columns([1.25,2,0.8],gap='medium')
    category=cat_col.selectbox('Metric category',list(SQUAD_METRIC_GROUPS),key='league_metric_category')
    available=[m for m in SQUAD_METRIC_GROUPS[category] if m in f.columns]
    metric=metric_col.selectbox('Ranking metric',available,format_func=squad_metric_label,key='league_metric_'+category)
    top=top_col.selectbox('Show',['Top 5','Top 10','Top 15','All'],index=2,key='league_top')
    if category=='Goalkeeping':f=f[f['Specific Position'].eq('GK')]
    ranked=squad_rank(f,metric)
    n=len(ranked) if top=='All' else int(top.split()[-1])
    shown=ranked.head(n).copy()
    st.caption(f'{len(shown)} of {len(ranked)} eligible players · {squad_metric_label(metric)}'+(' · Lowest values first' if metric in LOWER else ' · Highest values first')+(' · Goalkeepers only' if category=='Goalkeeping' else ''))
    if ranked.empty:
        st.info('No players match the selected filters and metric.')
    else:
        shown.insert(0,'Rank',range(1,len(shown)+1))
        cols=list(dict.fromkeys(['Rank','Player','Club','Age','Specific Position','Minutes Total',metric]))
        x=shown[cols].copy()
        config={
            'Rank':st.column_config.NumberColumn('#',format='%d',width=48),
            'Player':st.column_config.TextColumn('Player',width='medium'),
            'Club':st.column_config.TextColumn('Club',width='medium'),
            'Age':st.column_config.NumberColumn('Age',format='%d',width=58),
            'Specific Position':st.column_config.TextColumn('Role',width=65),
            'Minutes Total':st.column_config.NumberColumn('Minutes',format='%d',width=92),
        }
        if metric in PERCENT:
            x[metric]=x[metric]*100
            config[metric]=st.column_config.NumberColumn(squad_metric_label(metric),format='%.2f%%',width='medium')
        elif metric!='Minutes Total':
            config[metric]=st.column_config.NumberColumn(squad_metric_label(metric),format='%d' if metric.endswith('Total') else '%.2f',width='medium')
        else:
            config[metric]=st.column_config.NumberColumn('Minutes (total)',format='%d',width='medium')
        st.dataframe(x,hide_index=True,use_container_width=True,column_config=config,height=min(560,38+35*len(x)),row_height=35)
        st.caption('Select All to scroll through the entire filtered ranking. Click a column header to sort the visible table.')
        st.markdown('#### Metric leader')
        avatar(ranked.iloc[0])

with tabs[3]:
    st.header('Market Scouting');st.caption('External candidates only. Choose an age threshold and exposure minimum before screening.')
    f=filters('market');st.metric('Eligible candidates',len(f))
    if f.empty:st.info('No players match the filters.')
    else:
        metrics=st.multiselect('Select performance metrics',list(LABELS),default=['Goles','Goles esperados (xG)','Asistencias','Pases clave','Duelos en el suelo ganados %'],format_func=LABELS.get)
        cols=['Player','Club','Age','Specific Position','Minutes Total'];table(f,list(dict.fromkeys(cols+metrics)))
        st.download_button('Download filtered market (CSV)',f.to_csv(index=False).encode('utf-8-sig'),'filtered_market.csv','text/csv')
        st.subheader('Recruitment Fit')
        st.caption('Build a target profile and discover the ten highest-scoring candidates.')
        role_names={'GK':'Goalkeeper','FB':'Full-back','CB':'Centre-back','CM':'Central midfielder','AM':'Attacking midfielder','W':'Winger','ST':'Striker'}
        fit_role=st.selectbox('Fit role',ordered_groups(f['Specific Position'].map(role).unique()),format_func=lambda r:role_names.get(r,r),key='fitrole')
        pool=f[f['Specific Position'].map(role).eq(fit_role)].copy()
        fm=st.multiselect('Fit metrics',features(fit_role) if fit_role in ['GK','CB','CM','ST'] else list(LABELS),default=(features(fit_role) if fit_role in ['GK','CB','CM','ST'] else ['Pases clave','Regates completados']),format_func=LABELS.get,key='fitmetrics')
        if fm:
            st.markdown('**Metric importance**')
            st.caption('0 = exclude · 1 = low priority · 5 = highest priority')
            weight_cols=st.columns(3,gap='small')
            weights={}
            for i,m in enumerate(fm):
                with weight_cols[i%3]:
                    weights[m]=st.slider(LABELS[m],0,5,1,key='fit'+m)
            valid=[(m,v) for m,v in weights.items() if v>0]
            if valid:
                vals=[]
                for m,v in valid:
                    rank=pool[m].rank(pct=True,ascending=m not in LOWER)*100
                    vals.append(rank*v)
                pool['Fit']=sum(vals)/sum(v for m,v in valid)
                ranked=pool.dropna(subset=['Fit']).sort_values(['Fit','Minutes Total','Player'],ascending=[False,False,True]).head(10).copy()
                if ranked.empty:
                    st.info('No candidates have complete data for the selected weighted metrics.')
                else:
                    ranked.insert(0,'Rank',range(1,len(ranked)+1))
                    st.markdown('#### Top 10 · Recruitment Fit')
                    st.caption(f'{len(ranked)} ranked candidates shown · {pool.Fit.notna().sum()} with complete scores in the selected role. Updates automatically as weights and filters change.')
                    st.dataframe(ranked[['Rank']+cols+['Fit']],hide_index=True,use_container_width=True,height=38+35*len(ranked),row_height=35,column_config={
                        'Rank':st.column_config.NumberColumn('#',format='%d',width=48),
                        'Player':st.column_config.TextColumn('Player',width='medium'),
                        'Club':st.column_config.TextColumn('Club',width='medium'),
                        'Age':st.column_config.NumberColumn('Age',format='%d',width=58),
                        'Specific Position':st.column_config.TextColumn('Role',width=65),
                        'Minutes Total':st.column_config.NumberColumn('Minutes',format='%d',width=85),
                        'Fit':st.column_config.ProgressColumn('Fit score / 100',min_value=0,max_value=100,format='%.1f',width='medium')})
            else:
                st.info('Set at least one metric weight above zero to calculate the ranking.')
        else:
            st.info('Select at least one metric to calculate the ranking.')
        st.markdown('#### How Recruitment Fit works')
        st.markdown("""<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px;margin:6px 0 8px;">
<div style="border:1px solid #293b53;border-radius:8px;padding:10px 12px;background:#111e31;"><span style="color:#F4D342;font-weight:700;">01 · Choose</span><br><span style="font-size:13px;color:#cbd9ed;">Select role, metrics and importance (0–5).</span></div>
<div style="border:1px solid #293b53;border-radius:8px;padding:10px 12px;background:#111e31;"><span style="color:#F4D342;font-weight:700;">02 · Benchmark</span><br><span style="font-size:13px;color:#cbd9ed;">Convert each metric to a percentile within the filtered role group.</span></div>
<div style="border:1px solid #293b53;border-radius:8px;padding:10px 12px;background:#111e31;"><span style="color:#F4D342;font-weight:700;">03 · Rank</span><br><span style="font-size:13px;color:#cbd9ed;">Weight and average percentiles to rank the top 10 (0–100).</span></div>
</div>""",unsafe_allow_html=True)
        st.caption('Lower-is-better metrics are reversed. Zero-weight metrics are excluded; incomplete scores are not ranked. Fit is relative to the filtered group, not a probability of transfer success.')

def comparison_player(prefix, preferred):
    """Independent, club-first or direct-name player search."""
    st.markdown(f'#### Player {prefix.upper()}')
    mode=st.segmented_control('Search method', ['Club & position','Player name'], default='Club & position', key=f'compare_{prefix}_mode')
    if mode=='Player name':
        query=st.text_input('Search player',placeholder='Type a player name…',key=f'compare_{prefix}_query').strip()
        if not query:
            st.caption('Enter a name to find a player across all clubs.')
            return None
        # Accent-insensitive matching, with literal rather than regex search.
        import unicodedata
        def norm(value):
            return ''.join(ch for ch in unicodedata.normalize('NFKD',str(value).casefold()) if not unicodedata.combining(ch))
        pool=ALL[ALL.Player.map(norm).str.contains(norm(query),regex=False)].copy()
    else:
        clubs=sorted(ALL.Club.dropna().unique(),key=str.casefold)
        team=st.selectbox('Club',clubs,index=clubs.index(preferred.Club) if preferred.Club in clubs else 0,key=f'compare_{prefix}_club')
        pool=ALL[ALL.Club.eq(team)].copy()
        positions=['All positions']+ordered_positions(pool['Specific Position'].unique())
        pos=st.selectbox('Position',positions,key=f'compare_{prefix}_position_{team}')
        if pos!='All positions':
            pool=pool[pool['Specific Position'].eq(pos)]
    if pool.empty:
        st.info('No players match your search.')
        return None
    keys=pool.sort_values(['Player','Club']).Key.tolist()
    chosen=st.selectbox('Player',keys,index=keys.index(preferred.Key) if preferred.Key in keys else 0,key=f'compare_{prefix}_player_{mode}',placeholder='Select a player')
    if chosen is None:return None
    return pool[pool.Key.eq(chosen)].iloc[0]


def comparison_metrics(reference_player):
    """Select groups first, then combine metrics across the chosen groups."""
    group=role(reference_player['Specific Position'])
    defaults=features(reference_player['Specific Position'])
    categories=list(SQUAD_METRIC_GROUPS)
    initial=[c for c in categories if set(SQUAD_METRIC_GROUPS[c]) & set(defaults)]
    chosen=st.multiselect('Metric categories',categories,default=initial,key=f'comparison_categories_{group}')
    selected=[]
    if chosen:
        cols=st.columns(2)
        for i,c in enumerate(chosen):
            available=[m for m in SQUAD_METRIC_GROUPS[c] if m in LABELS and m in ALL.columns]
            with cols[i%2]:
                selected.extend(st.multiselect(c,available,default=[m for m in available if m in defaults],format_func=squad_metric_label,key=f'comparison_metrics_{group}_{c}'))
    return list(dict.fromkeys(selected))

with tabs[4]:
    st.header('Player Comparison')
    st.caption('Find players by club and position, or search directly by name.')
    left,right=st.columns(2)
    with left:
        a=comparison_player('a',ALL.iloc[0])
        if a is not None:avatar(a)
    with right:
        b=comparison_player('b',ALL.iloc[min(28,len(ALL)-1)])
        if b is not None:avatar(b)
    if a is not None and b is not None:
        ref=M[(M['Specific Position'].map(role)==role(a['Specific Position']))&(M['Minutes Total']>=450)]
        if role(a['Specific Position'])!=role(b['Specific Position']):st.warning('Different role groups. Percentiles use Player A’s role as the reference; interpret carefully.')
        st.subheader('Comparison metrics')
        metrics=comparison_metrics(a)
        if metrics and not ref.empty:radar([a,b],metrics,ref);st.caption(f'Percentile benchmark: {len(ref)} young players in the reference role (450+ minutes; ages up to 23).')
        if metrics:st.dataframe(pd.DataFrame({'Metric':[LABELS[m] for m in metrics],a.Player+' (A)':[show_value(a[m],m) for m in metrics],b.Player+' (B)':[show_value(b[m],m) for m in metrics]}),hide_index=True,use_container_width=True)
        else:st.info('Select at least one metric to display the comparison.')
    else:
        st.info('Select both players to display the comparison.')

with tabs[5]:
    st.header('Player Similarity & Replacement Finder');st.caption('Identify the three closest statistical profiles from the external young-player market.')
    a=pick_squad('similarity')
    if a is None:
        st.info('Select a reference player to find similar profiles.')
    else:
        avatar(a);c1,c2,c3=st.columns(3);age=c1.slider('Maximum candidate age',18,23,22,key='sim_age');mins=c2.slider('Minimum total minutes',0,1200,450,50,key='sim_minutes');exact=c3.checkbox('Exact position only',False)
        top,cols=similarities(a,M,age,mins,exact)
        if int(a['Minutes Total'])<450:st.warning('Reference player has fewer than 450 minutes; similarity may be unstable.')
        if top.empty:st.info('No comparable players with valid data under these filters. Lower the minutes threshold or expand the age range.')
        else:
            st.subheader('Top similar profiles');cards=st.columns(len(top))
            for col,(_,r) in zip(cards,top.iterrows()):
                with col:avatar(r);st.markdown(f'<div class="score">{r.Similarity:.1f}<small style="font-size:16px"> / 100</small></div>',unsafe_allow_html=True)
            table(top,['Player','Club','Age','Specific Position','Minutes Total','Similarity'])
            if len(top)<3:st.info('Fewer than three eligible profiles. No incompatible players are added to fill the ranking.')
            ref=M[(M['Specific Position'].map(role)==role(a['Specific Position']))&(M['Minutes Total']>=mins)&(M.Age<=age)];radar([a]+[r for _,r in top.iterrows()],cols,ref)
            rows={'Metric':[LABELS[m] for m in cols],a.Player:[show_value(a[m],m) for m in cols]};rows.update({r.Player:[show_value(r[m],m) for m in cols] for _,r in top.iterrows()});st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        # A compact, automatic explanation of the selected reference's actual role model.
        active_role=role(a['Specific Position'])
        profile_names={'GK':'Goalkeeper','CB':'Centre-back','FB':'Full-back','CM':'Central midfielder','AM':'Attacking midfielder','W':'Winger','ST':'Striker'}
        explanations={
            'GK':('Shot stopping, interventions and distribution describe the goalkeeper profile.','Clean sheets (team-dependent), finishing, dribbling and other outfield measures'),
            'CB':('Defensive interventions, duel efficiency and basic distribution describe central defenders.','Finishing, crossing and goalkeeper measures'),
            'FB':('Defending, dribbling, final-third passing and crossing capture the two-way full-back profile.','Finishing, goalkeeper measures and other non-selected duel indicators'),
            'CM':('Ball recovery, ground-duel efficiency, passing and creation capture central midfielders.','Finishing, crossing and goalkeeper measures'),
            'AM':('Chance creation, final-third passing, dribbling and shooting capture attacking midfielders.','Defensive duels, clearances and goalkeeper measures'),
            'W':('One-on-one ability, chance creation, crossing and goal threat capture wide attacking profiles.','Defensive interventions, aerial duels and goalkeeper measures'),
            'ST':('Finishing, shot volume, aerial presence and creative contributions capture strikers.','Interceptions, clearances, crossing and goalkeeper measures')}
        explanation,excluded=explanations.get(active_role,explanations['CM'])
        configured=features(a['Specific Position'])
        used=[squad_metric_label(m)+f" ({WEIGHTS.get(active_role,{}).get(m,1.0):g}×)" for m in cols]
        inactive=[squad_metric_label(m) for m in configured if m not in cols]
        with st.expander(f"Similarity methodology — {profile_names.get(active_role,active_role)} ({a['Specific Position']})",expanded=False):
            st.markdown(explanation+' **Used:** '+('; '.join(used) if used else 'No valid ranking under current filters')+'. **Excluded:** '+excluded+'; age, minutes, discipline and all other non-selected metrics are not similarity features.'+(' **Configured but not used in this run:** '+', '.join(inactive)+'.' if inactive else ''))
            st.caption('Min–max scaling within the eligible pool; weighted Euclidean distance converted to a 0–100 similarity score. Weights apply to squared differences. Age and minutes are eligibility filters; missing or constant metrics are not imputed. Similarity is not quality or tactical fit.')

st.divider();st.caption('Data: supplied SofaScore snapshots, not a live feed. Player metadata sources are recorded in the CSV; Player portraits: SofaScore (original images when available; otherwise supplied screenshot thumbnails). Statistical screening requires video/live validation.')
st.caption('Mario Rodenas Sistané · Independent application portfolio · Recruitment Data Analyst | [LinkedIn](https://www.linkedin.com/in/mario-rodenas-sistan%C3%A9-44ba52234/) · [Scouting Portfolio](https://mariorodenas.github.io/scouting-portfolio/)')
