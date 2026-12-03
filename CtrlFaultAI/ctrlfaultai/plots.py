import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix,roc_curve,precision_recall_curve
from scipy.signal import spectrogram
from sklearn.decomposition import PCA

def plots(out,hist,p,y,trace,att,records):
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=600); fig.savefig(out/(name+'.pdf')); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(8,3)); ax[0].plot([r['train_loss'] for r in hist],label='Train'); ax[0].plot([r['val_loss'] for r in hist],label='Validation'); ax[0].legend(); ax[0].set(xlabel='Epoch',ylabel='Loss'); ax[1].plot([r['val_accuracy'] for r in hist]); ax[1].set(xlabel='Epoch',ylabel='Accuracy'); save(fig,'learning')
    fig,ax=plt.subplots(); cm=confusion_matrix(y,p.argmax(1),labels=range(6)); im=ax.imshow(cm); fig.colorbar(im); ax.set(xlabel='Predicted class',ylabel='True class');
    for i in range(6):
        for j in range(6): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    save(fig,'confusion')
    fig,ax=plt.subplots(1,2,figsize=(8,3));
    for k in np.unique(y):
        if len(np.unique(y==k))<2: continue
        f,t,_=roc_curve(y==k,p[:,k]); pr,re,_=precision_recall_curve(y==k,p[:,k]); ax[0].plot(f,t,label=str(k)); ax[1].plot(re,pr,label=str(k))
    ax[0].set(xlabel='False positive rate',ylabel='True positive rate'); ax[1].set(xlabel='Recall',ylabel='Precision'); ax[1].legend(); save(fig,'roc_pr')
    fig,ax=plt.subplots(1,2,figsize=(8,3)); ax[0].plot(np.minimum.accumulate([r['fitness'] for r in trace])); ax[0].set(xlabel='Candidate evaluation',ylabel='Best fitness'); ax[1].scatter([r['latency_ms'] for r in trace],[r['val_loss'] for r in trace]); ax[1].set(xlabel='Latency (ms)',ylabel='Validation loss'); save(fig,'igwo')
    fig,ax=plt.subplots(); im=ax.imshow(att,aspect='auto'); fig.colorbar(im); ax.set(xlabel='Pooled temporal position',ylabel='Test sequence'); save(fig,'attention')
    fig,ax=plt.subplots(2,2,figsize=(8,6)); normal=next((r for r in records if r['label']==0),records[0]); fault=next((r for r in records if r['label']!=0),records[-1]);
    for r in [normal,fault]:
        x=r['x'][:,0]; fs=r['fs']; ax[0,0].plot(np.arange(len(x))/fs,x,label=str(r['label'])); ax[0,1].plot(np.fft.rfftfreq(len(x),1/fs),abs(np.fft.rfft(x)),label=str(r['label']))
    ax[0,0].set(xlabel='Time (s)',ylabel='Amplitude'); ax[0,1].set(xlabel='Frequency (Hz)',ylabel='Magnitude'); ax[0,0].legend(); f,t,s=spectrogram(fault['x'][:,0],fault['fs']); ax[1,0].pcolormesh(t,f,10*np.log10(s+1e-12)); ax[1,0].set(xlabel='Time (s)',ylabel='Frequency (Hz)'); z=PCA(2).fit_transform(p); ax[1,1].scatter(z[:,0],z[:,1],c=y,s=8); ax[1,1].set(xlabel='Probability PC1',ylabel='Probability PC2'); save(fig,'eda')
