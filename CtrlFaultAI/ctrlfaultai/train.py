import random,time,copy
import numpy as np
import torch
from torch.utils.data import TensorDataset,DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, balanced_accuracy_score, matthews_corrcoef, confusion_matrix, roc_auc_score, average_precision_score
from .model import XLightDetect

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def predict(model,x,device,batch=128):
    model.eval(); out=[]
    with torch.no_grad():
        for a in np.array_split(x,max(1,int(np.ceil(len(x)/batch)))): out.append(model(torch.as_tensor(a,device=device)).softmax(1).cpu().numpy())
    return np.concatenate(out)

def fit(train,val,h,epochs,device,seed,variant='full',patience=10):
    seed_all(seed); x,y,_=train; model=XLightDetect(x.shape[-1],**{k:v for k,v in h.items() if k not in ('lr','batch')},variant=variant).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=h.get('lr',.001)); counts=np.bincount(y,minlength=6); weights=np.divide(len(y),6*counts,out=np.zeros(6,float),where=counts>0); loss=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device)); val_loss=torch.nn.CrossEntropyLoss()
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y).long()),batch_size=h.get('batch',64),shuffle=True)
    best=float('inf'); state=None; history=[]; bad=0
    for epoch in range(epochs):
        model.train(); ls=[]
        for a,b in loader:
            opt.zero_grad(); l=loss(model(a.to(device)),b.to(device)); l.backward(); opt.step(); ls.append(l.item())
        p=predict(model,val[0],device); v=float(-np.log(np.maximum(p[np.arange(len(p)),val[1]],1e-12)).mean()); history.append(dict(epoch=epoch+1,train_loss=float(np.mean(ls)),val_loss=v,val_accuracy=float(accuracy_score(val[1],p.argmax(1)))))
        if v<best: best=v; state=copy.deepcopy(model.state_dict()); bad=0
        else: bad+=1
        if bad>=patience: break
    model.load_state_dict(state); return model,history,best

def latency(model,x,device,n=30):
    model.eval(); a=torch.as_tensor(x[:1],device=device); times=[]
    def sync():
        if str(device).startswith('cuda'): torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(5): model(a)
        for _ in range(n):
            sync(); t=time.perf_counter(); model(a); sync(); times.append((time.perf_counter()-t)*1000)
    return dict(mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),p99_ms=float(np.percentile(times,99)),deadline_violation=float(np.mean(np.array(times)>15)),throughput=float(1000/np.mean(times)))

def metrics(y,p):
    pred=p.argmax(1); labels=np.unique(y); cm=confusion_matrix(y,pred,labels=np.arange(6)); result=dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=labels,average='macro',zero_division=0),precision=precision_score(y,pred,labels=labels,average='macro',zero_division=0),recall=recall_score(y,pred,labels=labels,average='macro',zero_division=0),weighted_f1=f1_score(y,pred,average='weighted',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred),mcc=matthews_corrcoef(y,pred),confusion=cm.tolist(),false_alarm=float(cm[0,1:].sum()/max(1,cm[0].sum())),missed_detection=float(cm[1:,0].sum()/max(1,cm[1:].sum())))
    binary=np.eye(6)[y]; result['roc_auc']=float(np.mean([roc_auc_score(binary[:,k],p[:,k]) for k in labels if len(np.unique(binary[:,k]))==2])) if len(labels)>1 else None; result['pr_auc']=float(np.mean([average_precision_score(binary[:,k],p[:,k]) for k in labels])); return result
