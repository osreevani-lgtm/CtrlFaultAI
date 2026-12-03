import argparse,time,json
from pathlib import Path
import torch,numpy as np,pandas as pd,joblib
from ctrlfaultai.model import XLightDetect
from ctrlfaultai.data import LABELS,load_manifest,sequences

def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['export','benchmark','stream']); p.add_argument('--run',default='outputs/42'); p.add_argument('--runtime',choices=['torch','onnx'],default='torch'); p.add_argument('--manifest'); a=p.parse_args(); root=Path(a.run); torch.set_num_threads(2); ck=torch.load(root/'model.pt',map_location='cpu',weights_only=False); m=XLightDetect(ck['features'],**{k:v for k,v in ck['h'].items() if k not in ('lr','batch')}); m.load_state_dict(ck['state']); m.eval(); x=np.load(root/'test_sample.npz')['x']; sample=torch.from_numpy(x[:1]);
    if a.command=='export':
        import onnxruntime as ort
        torch.onnx.export(m,(sample,),str(root/'model.onnx'),input_names=['features'],output_names=['logits'],opset_version=17); sess=ort.InferenceSession(str(root/'model.onnx'),providers=['CPUExecutionProvider']); actual=sess.run(None,{'features':x[:1]})[0]; np.testing.assert_allclose(actual,m(sample).detach().numpy(),rtol=1e-3,atol=1e-4); print('ONNX parity passed'); return
    if a.runtime=='onnx':
        import onnxruntime as ort
        sess=ort.InferenceSession(str(root/'model.onnx'),providers=['CPUExecutionProvider']); infer=lambda z:sess.run(None,{'features':z})[0]
    else:
        def infer(z):
            with torch.no_grad(): return m(torch.from_numpy(z)).numpy()
    if a.command=='benchmark':
        for _ in range(10): infer(x[:1])
        ts=[]
        for _ in range(100):
            t=time.perf_counter(); infer(x[:1]); ts.append((time.perf_counter()-t)*1000)
        result=dict(runtime=a.runtime,mean_ms=np.mean(ts),p95_ms=np.percentile(ts,95),p99_ms=np.percentile(ts,99),deadline_violation=np.mean(np.array(ts)>15)); print(result); (root/'benchmark.json').write_text(json.dumps(result)); return
    if a.manifest:
        cfg=ck['cfg']; scaler=joblib.load(root/'scaler.joblib'); xs=[]
        for r in load_manifest(a.manifest): xs.extend(sequences(r,cfg['window'],cfg['stride'],cfg['steps'],cfg['features']))
        x=np.asarray(xs); x=scaler.transform(x.reshape(-1,x.shape[-1])).reshape(x.shape).astype('float32')
    events=[]
    for z in x:
        t=time.perf_counter(); logits=infer(z[None])[0]; prob=np.exp(logits-logits.max()); prob/=prob.sum(); k=int(prob.argmax()); action='review_uncertain' if prob[k]<.6 else ['continue','critical_alert','isolation_recommendation','maintenance_warning','thermal_alert','escalate'][k]; events.append(dict(timestamp=time.time(),fault=LABELS[k],confidence=float(prob[k]),action=action,latency_ms=(time.perf_counter()-t)*1000,simulated=True))
    pd.DataFrame(events).to_csv(root/'stream.csv',index=False); print('Advisory events:',len(events))
if __name__=='__main__': main()
