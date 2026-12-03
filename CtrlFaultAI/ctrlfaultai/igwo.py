import numpy as np
SPACE={'filters':[16,32,64,96],'filters2':[32,64,128],'kernel':[3,5,7],'hidden':[16,32,48,64,96],'attention':[16,32,64,128],'batch':[16,32,64,128]}
def decode(x):
    h={k:v[min(len(v)-1,int(x[i]*len(v)))] for i,(k,v) in enumerate(SPACE.items())}; h.update(dropout=float(.1+.4*x[6]),lr=float(10**(-4+x[7]*np.log10(50)))); return h

def optimize(objective,population=8,generations=10,seed=42,method='igwo'):
    if population<3 or generations<1: raise ValueError('Need >=3 wolves and >=1 generation')
    rng=np.random.default_rng(seed); x=rng.uniform(.01,.99,(population,8)); z=x.copy()
    if method=='igwo':
        for _ in range(7): x=4*x*(1-x)
    best=None; trace=[]
    for g in range(generations):
        scores=[]
        for row in x:
            h=decode(row); f,details=objective(h); scores.append(f); trace.append(dict(generation=g,fitness=float(f),**h,**details))
            if best is None or f<best[0]: best=(f,h)
        leaders=x[np.argsort(scores)[:3]].copy(); a=2*(1-g/max(1,generations-1))
        if method=='random': x=rng.random(x.shape); continue
        proposals=[]
        for leader in leaders:
            A=a*(2*rng.random(x.shape)-1); C=2*rng.random(x.shape); proposals.append(leader-A*abs(C*leader-x))
        x=np.mean(proposals,axis=0)
        if method=='igwo': z=4*z*(1-z); x+=.15*(1-g/generations)*(2*z-1)
        x=np.clip(x,0,1)
    return best[1],trace
