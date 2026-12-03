import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal, stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from PIL import Image

LABELS=['normal','short_circuit','open_circuit','mechanical','thermal','mixed']
CHANNELS=['voltage','current','vibration','temperature']

def synthetic(seed=42,groups=10,length=4096,fs=12000):
    r=np.random.default_rng(seed); t=np.arange(length)/fs
    for k in range(6):
        for j in range(groups):
            f=r.uniform(45,55); a=r.uniform(.8,1.2); phase=r.uniform(0,6.28)
            v=a*np.sin(2*np.pi*f*t+phase); i=.7*v; vib=.12*np.sin(2*np.pi*180*t); temp=30+2*t
            if k in (1,5): i*=2.5; v*=.7
            if k==2: i*=.05
            if k in (3,5): vib+=.6*np.sin(2*np.pi*740*t)*(1+.5*np.sin(2*np.pi*30*t))
            if k in (4,5): temp+=25+20*t
            x=np.stack([v,i,vib,temp],1)+r.normal(0,.035,(length,4))
            yield dict(id=f'{k}-{j}',label=k,x=x,fs=fs,condition=str(j%3),thermal=None)

def load_manifest(path):
    path=Path(path); df=pd.read_csv(path); required={'path','group','label','fs'}
    if not required<=set(df): raise ValueError(f'Manifest requires {required}')
    if df.group.duplicated().any(): raise ValueError('Use one continuous recording per group; merge repeated group files before loading')
    for _,row in df.iterrows():
        p=path.parent/str(row.path); table=pd.read_csv(p); cols=[c for c in CHANNELS if c in table]
        if not cols: raise ValueError(f'No recognized channels: {p}')
        x=table[cols].interpolate(limit_direction='both').to_numpy(float)
        if not np.isfinite(x).all(): raise ValueError(f'Nonfinite signal: {p}')
        label=str(row.label); k=LABELS.index(label) if label in LABELS else int(label)
        if not 0<=k<6 or float(row.fs)<=0: raise ValueError('Invalid label or sampling frequency')
        thermal=None
        if 'thermal_path' in row and pd.notna(row.thermal_path): thermal=thermal_features(path.parent/str(row.thermal_path))
        yield dict(id=str(row.group),label=k,x=x,fs=float(row.fs),condition=str(row.get('condition','unknown')),thermal=thermal,channels=cols)

def thermal_features(path):
    x=np.asarray(Image.open(path).convert('L'),float); h=np.bincount(x.astype(int).ravel(),minlength=256); gy,gx=np.gradient(x)
    return np.array([x.mean(),x.std(),stats.entropy(h),np.hypot(gx,gy).mean()])

def split(records,seed):
    y=[a['label'] for a in records]; a,b=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=seed)
    v,t=train_test_split(b,test_size=.5,stratify=np.array(y)[b],random_state=seed)
    return [[records[i] for i in s] for s in (a,v,t)]

def vmd(x,k=3,alpha=2000,iterations=30):
    # ADMM-style variational narrow-band decomposition on positive frequencies, zero dual step (noise tolerance).
    n=len(x); f=np.fft.rfftfreq(n); spec=np.fft.rfft(x); u=np.zeros((k,len(f)),complex); omega=np.linspace(0,.5,k,endpoint=False)
    for _ in range(iterations):
        old=u.copy()
        for j in range(k):
            residual=spec-u.sum(0)+u[j]; u[j]=residual/(1+alpha*(f-omega[j])**2)
            power=abs(u[j])**2; omega[j]=(f@power)/(power.sum()+1e-12)
        if np.linalg.norm(u-old)/(np.linalg.norm(old)+1e-12)<1e-5: break
    return np.fft.irfft(u,n=n,axis=1),omega

def dwt(x,levels=3):
    # Orthogonal Haar DWT, with reflection padding for odd lengths.
    out=[]
    for _ in range(levels):
        if len(x)%2: x=np.pad(x,(0,1),mode='edge')
        a=(x[::2]+x[1::2])/np.sqrt(2); d=(x[::2]-x[1::2])/np.sqrt(2); out.append(d); x=a
    return out+[x]

def features(w,fs,mode='full'):
    out=[]
    for raw in w.T:
        x=signal.savgol_filter(raw,11,3); z=(x-x.mean())/(x.std()+1e-8)
        rms=np.sqrt(np.mean(x*x)); vals=[x.mean(),rms,x.std(),np.ptp(x),np.max(abs(x))/(rms+1e-8),stats.skew(z) if z.std()>1e-7 else 0,stats.kurtosis(z) if z.std()>1e-7 else 0]
        if mode in ('fft','dwt','full','no_vmd'):
            p=abs(np.fft.rfft(z))**2; vals += [p.sum()/len(z)**2,np.fft.rfftfreq(len(z),1/fs)[p.argmax()]]
        if mode in ('dwt','full','no_vmd'): vals += [np.mean(a*a) for a in dwt(z)]
        if mode=='full':
            modes,omega=vmd(z); vals += list(np.mean(modes*modes,axis=1))+list(omega*fs)
        out.extend(vals)
    return np.nan_to_num(out).astype(np.float32)

def sequences(record,window=256,stride=128,steps=8,mode='full'):
    x=record['x']; f=[]
    for start in range(0,len(x)-window+1,stride):
        v=features(x[start:start+window],record['fs'],mode)
        if record.get('thermal') is not None: v=np.r_[v,record['thermal']]
        f.append(v)
    return np.array([f[j:j+steps] for j in range(0,len(f)-steps+1, max(1,steps//2))],dtype=np.float32)

def prepare(parts, cfg):
    schemas={(tuple(r.get('channels',CHANNELS)),r.get('thermal') is not None) for part in parts for r in part}
    if len(schemas)!=1: raise ValueError('Use consistent signal channels and thermal pairing within a run')
    result=[]
    for part in parts:
        xs=[]; ys=[]; gs=[]
        for rec in part:
            a=sequences(rec,cfg['window'],cfg['stride'],cfg['steps'],cfg.get('features','full'))
            if len(a): xs.extend(a); ys.extend([rec['label']]*len(a)); gs.extend([rec['id']]*len(a))
        if not xs: raise ValueError('No complete sequences: increase recording duration or reduce window/steps')
        result.append((np.asarray(xs),np.asarray(ys),np.asarray(gs)))
    scaler=StandardScaler().fit(result[0][0].reshape(-1,result[0][0].shape[-1]))
    return [(scaler.transform(x.reshape(-1,x.shape[-1])).reshape(x.shape).astype('float32'),y,g) for x,y,g in result],scaler
