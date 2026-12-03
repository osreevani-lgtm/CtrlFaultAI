import argparse,json,time,platform
from pathlib import Path
import numpy as np,pandas as pd,torch,yaml,joblib,psutil
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from ctrlfaultai.data import synthetic,load_manifest,split,prepare
from ctrlfaultai.train import fit,predict,metrics,latency
from ctrlfaultai.igwo import optimize
from ctrlfaultai.plots import plots

def main():
    p=argparse.ArgumentParser(); p.add_argument('--profile',choices=['smoke','colab','research'],default='smoke'); p.add_argument('--dataset',choices=['synthetic','motor_ac','motor_dc','thermal_ir'],default='synthetic'); p.add_argument('--manifest'); p.add_argument('--data-dir'); p.add_argument('--output',default='outputs'); p.add_argument('--device',default='auto'); p.add_argument('--suite',action='store_true'); p.add_argument('--target-manifest'); p.add_argument('--seed',type=int); a=p.parse_args()
    cfg=yaml.safe_load((Path(__file__).parent/'configs'/f'{a.profile}.yaml').read_text()); device='cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device; torch.set_num_threads(2); root=Path(a.output); root.mkdir(parents=True,exist_ok=True); allrows=[]
    for seed in [a.seed] if a.seed is not None else cfg['seeds']:
        out=root/str(seed); out.mkdir(exist_ok=True); records=list(synthetic(seed,cfg['groups'],cfg['length'])) if a.dataset=='synthetic' else list(load_manifest(a.manifest or Path(a.data_dir or f'data/{a.dataset}')/'manifest.csv')); parts=split(records,seed); (out/'split.json').write_text(json.dumps([[r['id'] for r in part] for part in parts])); data,scaler=prepare(parts,cfg); tr,va,te=data; joblib.dump(scaler,out/'scaler.joblib'); rows=[]; start=time.perf_counter()
        def objective(h,variant='full',weight=.2):
            m,_,l=fit(tr,va,h,cfg['candidate_epochs'],device,seed,variant); ms=latency(m,va[0],device,10)['mean_ms']; return (1-float(predict(m,va[0],device).argmax(1).__eq__(va[1]).mean()) if weight==0 else (1-weight)*l+weight*ms/15),dict(val_loss=l,latency_ms=ms)
        h,trace=optimize(objective,cfg['population'],cfg['generations'],seed); pd.DataFrame(trace).to_csv(out/'igwo.csv',index=False); search_seconds=time.perf_counter()-start
        def evaluate(name,model,x=te[0],y=te[1]):
            prob=predict(model,x,device); r=metrics(y,prob); r.update(latency(model,x,device),model=name,parameters=sum(p.numel() for p in model.parameters()),seed=seed); rows.append(r); return prob
        model,hist,_=fit(tr,va,h,cfg['epochs'],device,seed); prob=evaluate('CtrlFaultAI',model); torch.save(dict(state=model.state_dict(),h=h,features=tr[0].shape[-1],cfg=cfg,dataset=a.dataset),out/'model.pt'); pd.DataFrame(hist).to_csv(out/'history.csv',index=False); pd.DataFrame(dict(group=te[2],label=te[1],prediction=prob.argmax(1),**{f'p{i}':prob[:,i] for i in range(6)})).to_csv(out/'predictions.csv',index=False)
        with torch.no_grad(): _,att=model(torch.from_numpy(te[0][:128]).to(device),True)
        np.save(out/'attention.npy',att.cpu().numpy()); np.savez(out/'test_sample.npz',x=te[0][:16],y=te[1][:16]); plots(out,hist,prob,te[1],trace,att.cpu().numpy(),records)
        if a.suite:
            for name,cl in [('SVM',SVC(probability=True,random_state=seed)),('RandomForest',RandomForestClassifier(n_estimators=100,random_state=seed,n_jobs=2))]:
                cl.fit(tr[0].reshape(len(tr[0]),-1),tr[1]); raw=cl.predict_proba(te[0].reshape(len(te[0]),-1)); pp=np.zeros((len(raw),6)); pp[:,cl.classes_]=raw; rows.append(dict(model=name,seed=seed,**metrics(te[1],pp)))
            for variant in ['cnn','lstm','bilstm','no_attention','no_cnn','no_rnn','full']:
                mm,_,_=fit(tr,va,{},cfg['epochs'],device,seed,variant); evaluate('unoptimized' if variant=='full' else variant,mm)
            for method in ['gwo','random','accuracy_only']:
                hh,tt=optimize(lambda hp: objective(hp,weight=0 if method=='accuracy_only' else .2),cfg['population'],cfg['generations'],seed,'igwo' if method=='accuracy_only' else method); pd.DataFrame(tt).to_csv(out/f'{method}.csv',index=False); mm,_,_=fit(tr,va,hh,cfg['epochs'],device,seed); evaluate(method,mm)
            for mode in ['stat','fft','dwt']:
                dd,_=prepare(parts,{**cfg,'features':mode}); mm,_,_=fit(dd[0],dd[1],h,cfg['epochs'],device,seed); evaluate('features_'+mode,mm,dd[2][0],dd[2][1])
            from ctrlfaultai.data import sequences
            rng=np.random.default_rng(seed); noise=[]
            for snr in [-5,0,5,10,15,20,30]:
                xx=[]; yy=[]
                for r in parts[2]:
                    s=r['x']; n=rng.normal(size=s.shape)*np.std(s,axis=0)*10**(-snr/20); z=sequences({**r,'x':s+n},cfg['window'],cfg['stride'],cfg['steps'],cfg['features']); xx.extend(z); yy.extend([r['label']]*len(z))
                z=np.asarray(xx); z=scaler.transform(z.reshape(-1,z.shape[-1])).reshape(z.shape).astype('float32'); noise.append(dict(snr=snr,**metrics(np.array(yy),predict(model,z,device))))
            pd.DataFrame(noise).to_csv(out/'noise.csv',index=False)
        if a.target_manifest:
            from ctrlfaultai.data import sequences
            target=list(load_manifest(a.target_manifest)); source_channels=records[0].get('channels',['voltage','current','vibration','temperature']); xx=[]; yy=[]
            for r in target:
                if r.get('channels')!=source_channels or (r.get('thermal') is None)!=(records[0].get('thermal') is None): raise ValueError('Cross-device requires matching channel order and modality')
                if r['label'] not in set(tr[1]): continue
                z=sequences(r,cfg['window'],cfg['stride'],cfg['steps'],cfg['features']); xx.extend(z); yy.extend([r['label']]*len(z))
            if not xx: raise ValueError('No shared target sequences')
            z=np.asarray(xx); z=scaler.transform(z.reshape(-1,z.shape[-1])).reshape(z.shape).astype('float32'); evaluate('cross_device',model,z,np.array(yy))
        pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); allrows.extend(rows); (out/'metadata.json').write_text(json.dumps(dict(dataset=a.dataset,seed=seed,device=device,platform=platform.platform(),torch=torch.__version__,search_seconds=search_seconds,model_bytes=(out/'model.pt').stat().st_size,rss_bytes=psutil.Process().memory_info().rss,hyperparameters=h),indent=2)); print(seed,rows[0]['accuracy'],rows[0]['macro_f1'],flush=True)
    df=pd.DataFrame(allrows); df.to_csv(root/'all_metrics.csv',index=False); df.groupby('model')[['accuracy','macro_f1']].agg(['mean','std','count']).to_csv(root/'summary.csv')
    if df.seed.nunique()>1:
        from scipy.stats import wilcoxon,t
        base=df[df.model=='CtrlFaultAI'].set_index('seed'); tests=[]
        for name,g in df.groupby('model'):
            if name=='CtrlFaultAI': continue
            delta=(base.macro_f1-g.set_index('seed').macro_f1).dropna(); n=len(delta)
            if n>1: tests.append(dict(model=name,n=n,p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.,mean_difference=delta.mean(),ci_halfwidth=t.ppf(.975,n-1)*delta.std()/np.sqrt(n)))
        tests.sort(key=lambda r:r['p']); running=0
        for i,r in enumerate(tests): running=max(running,min(1,r['p']*(len(tests)-i))); r['holm_p']=running
        pd.DataFrame(tests).to_csv(root/'paired_tests.csv',index=False)
if __name__=='__main__': main()
