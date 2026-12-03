import os, math, sqlite3, logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier

BASE = Path(__file__).resolve().parent.parent
DB = BASE / 'data' / 'fires.db'
MODEL_DIR = BASE / 'ml'
MODEL_FILE = MODEL_DIR / 'fire_model.joblib'
FIRMS_KEY = os.getenv('FIRMS_MAP_KEY', '').strip()
FIRMS_SOURCE = os.getenv('FIRMS_SOURCE', 'VIIRS_NOAA21_NRT')
OVERPASS_URL = os.getenv('OVERPASS_URL', 'https://overpass-api.de/api/interpreter')

app = FastAPI(title='Industrial Fire AI', version='1.0.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
logging.basicConfig(level=logging.INFO)


def db_init():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute('''CREATE TABLE IF NOT EXISTS detections(
        id INTEGER PRIMARY KEY AUTOINCREMENT, latitude REAL, longitude REAL,
        acq_date TEXT, acq_time TEXT, satellite TEXT, instrument TEXT,
        confidence TEXT, frp REAL, brightness REAL, bright_ti4 REAL,
        bright_ti5 REAL, daynight TEXT, source TEXT, created_at TEXT)''')
    con.commit(); con.close()


def demo_data(days=7):
    rng = np.random.default_rng(42)
    # Chennai/Coimbatore-like sample points for offline demo mode
    centers = [(11.02, 76.95), (13.08, 80.27), (11.10, 77.34), (12.99, 80.22)]
    rows=[]
    now=datetime.now(timezone.utc)
    for i,(lat,lon) in enumerate(centers):
        for d in range(days):
            if rng.random() < .75:
                n=int(rng.integers(1,4))
                for _ in range(n):
                    rows.append({'latitude':lat+rng.normal(0,.004),'longitude':lon+rng.normal(0,.004),
                    'acq_date':(now-timedelta(days=d)).date().isoformat(),'acq_time':str(int(rng.integers(0,2359))).zfill(4),
                    'satellite':'DEMO','instrument':'VIIRS','confidence':rng.choice(['n','h','l']),
                    'frp':float(rng.uniform(8,180)), 'bright_ti4':float(rng.uniform(320,390)),
                    'bright_ti5':float(rng.uniform(290,330)), 'daynight':rng.choice(['D','N']), 'source':'DEMO'} )
    return pd.DataFrame(rows)


def fetch_firms(lat: float, lon: float, radius_km: float, days: int):
    if not FIRMS_KEY:
        return demo_data(days)
    delta=radius_km/111.0
    bbox=f'{lon-delta},{lat-delta},{lon+delta},{lat+delta}'
    url=f'https://firms.modaps.eosdis.nasa.gov/api/area/csv/{FIRMS_KEY}/{FIRMS_SOURCE}/{bbox}/{days}'
    r=requests.get(url, timeout=45); r.raise_for_status()
    if not r.text.strip(): return pd.DataFrame()
    df=pd.read_csv(pd.io.common.StringIO(r.text))
    if 'brightness' in df.columns and 'bright_ti4' not in df.columns: df['bright_ti4']=df['brightness']
    if 'bright_ti4' not in df.columns: df['bright_ti4']=np.nan
    if 'bright_ti5' not in df.columns: df['bright_ti5']=np.nan
    if 'frp' not in df.columns: df['frp']=0.0
    df['source']=FIRMS_SOURCE
    return df


def nearby_osm(lat, lon, radius_m=1500):
    q=f'''[out:json][timeout:20];(nwr(around:{radius_m},{lat},{lon})[landuse=industrial];nwr(around:{radius_m},{lat},{lon})[industrial];nwr(around:{radius_m},{lat},{lon})[amenity=hospital];nwr(around:{radius_m},{lat},{lon})[amenity=school];nwr(around:{radius_m},{lat},{lon})[highway];nwr(around:{radius_m},{lat},{lon})[railway];nwr(around:{radius_m},{lat},{lon})[building=industrial];);out center tags;'''
    try:
        data=requests.post(OVERPASS_URL,data=q,timeout=30).json()
        els=data.get('elements',[])
    except Exception as e:
        logging.warning('OSM unavailable: %s',e); return {'industrial':0,'hospitals':0,'schools':0,'roads':0,'railways':0}
    counts={'industrial':0,'hospitals':0,'schools':0,'roads':0,'railways':0}
    for e in els:
        t=e.get('tags',{})
        if t.get('landuse')=='industrial' or 'industrial' in t or t.get('building')=='industrial': counts['industrial']+=1
        if t.get('amenity')=='hospital': counts['hospitals']+=1
        if t.get('amenity')=='school': counts['schools']+=1
        if 'highway' in t: counts['roads']+=1
        if 'railway' in t: counts['railways']+=1
    return counts


def model():
    # Domain-inspired synthetic training set. Replace with labelled FIRMS/OSM incidents for production.
    rng=np.random.default_rng(7); n=2500
    X=np.column_stack([rng.uniform(0,220,n),rng.uniform(300,410,n),rng.uniform(0,10,n),rng.uniform(0,30,n),rng.uniform(0,50,n)])
    industrial=(X[:,0]>35)+(X[:,2]>2)+(X[:,3]>5)
    y=np.where((industrial+ (X[:,1]>350))>=2, 'industrial_fire', np.where((X[:,0]<18)&(X[:,1]<340),'likely_false_positive','vegetation_fire'))
    m=RandomForestClassifier(n_estimators=180,random_state=7,class_weight='balanced'); m.fit(X,y); return m

MODEL=model()


def classify(frp, bright, industrial, persistence, distance_road, hospitals):
    x=np.array([[frp,bright,industrial,persistence,distance_road/1000,hospitals]],dtype=float)
    # model trained on first five features; hospitals is used separately for risk
    pred=MODEL.predict(x[:,:5])[0]
    proba=float(max(MODEL.predict_proba(x[:,:5])[0]))
    if persistence>=3 and industrial>0: pred='persistent_thermal_source'
    risk=min(100, 0.38*min(frp,180)/180*100 + 0.22*min(industrial,10)/10*100 + 0.25*min(persistence,7)/7*100 + 0.15*max(0,1-distance_road/1500)*100)
    risk=min(100, risk + min(hospitals,3)*3)
    return pred,round(proba,3),round(risk,1)


def analyze(df, center_lat, center_lon):
    if df.empty: return []
    for c in ['latitude','longitude','frp','bright_ti4','bright_ti5']: df[c]=pd.to_numeric(df.get(c),errors='coerce')
    df=df.dropna(subset=['latitude','longitude']).copy()
    coords=np.radians(df[['latitude','longitude']].values)
    labels=DBSCAN(eps=0.006/min(1,max(math.cos(math.radians(center_lat)),.2)),min_samples=1,metric='haversine').fit_predict(coords)
    df['cluster']=labels
    out=[]
    for cid,g in df.groupby('cluster'):
        lat=float(g.latitude.mean()); lon=float(g.longitude.mean())
        osm=nearby_osm(lat,lon)
        persistence=int(g.acq_date.nunique()) if 'acq_date' in g else len(g)
        distance_road=1000 if osm['roads']==0 else 300
        pred,conf,risk=classify(float(g.frp.max()),float(g.bright_ti4.max()),osm['industrial'],persistence,distance_road,osm['hospitals'])
        out.append({'cluster_id':int(cid),'latitude':round(lat,6),'longitude':round(lon,6),'detections':int(len(g)),
                    'persistence_days':persistence,'max_frp':round(float(g.frp.max()),2),'max_brightness':round(float(g.bright_ti4.max()),2),
                    'classification':pred,'confidence':conf,'risk_score':risk,'osm':osm,
                    'satellites':sorted(set(g.satellite.astype(str)))})
    return sorted(out,key=lambda x:x['risk_score'],reverse=True)


@app.on_event('startup')
def startup(): db_init()

@app.get('/api/health')
def health(): return {'status':'ok','firms_configured':bool(FIRMS_KEY),'mode':'live' if FIRMS_KEY else 'demo'}

@app.get('/api/fires')
def fires(lat:float=Query(11.0168),lon:float=Query(76.9558),radius_km:float=Query(60,gt=1,le=500),days:int=Query(7,ge=1,le=10)):
    try: df=fetch_firms(lat,lon,radius_km,days); results=analyze(df,lat,lon)
    except requests.HTTPError as e: raise HTTPException(502,f'NASA FIRMS request failed: {e}')
    except Exception as e: logging.exception(e); raise HTTPException(500,str(e))
    return {'mode':'live' if FIRMS_KEY else 'demo','center':{'lat':lat,'lon':lon},'count':len(results),'detections':results}

@app.get('/api/osm')
def osm(lat:float,lon:float,radius_m:int=1500): return nearby_osm(lat,lon,radius_m)

@app.get('/')
def index(): return FileResponse(BASE/'frontend'/'index.html')
