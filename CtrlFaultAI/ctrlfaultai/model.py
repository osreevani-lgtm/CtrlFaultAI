import torch
from torch import nn

class XLightDetect(nn.Module):
    def __init__(self,features,classes=6,filters=64,filters2=128,kernel=3,hidden=64,attention=64,dropout=.3,variant='full'):
        super().__init__(); self.variant=variant
        self.cnn=nn.Sequential(nn.Conv1d(features,filters,kernel,padding=kernel//2),nn.BatchNorm1d(filters),nn.ReLU(),nn.Conv1d(filters,filters2,kernel,padding=kernel//2),nn.BatchNorm1d(filters2),nn.ReLU(),nn.MaxPool1d(2)) if variant not in ('no_cnn','lstm','bilstm') else None
        dim=filters2 if self.cnn else features
        self.rnn=nn.LSTM(dim,hidden,batch_first=True,bidirectional=variant!='lstm') if variant not in ('cnn','no_rnn') else None
        dim=hidden*(1 if variant=='lstm' else 2) if self.rnn else dim
        self.att=nn.Sequential(nn.Linear(dim,attention),nn.Tanh(),nn.Linear(attention,1)) if variant not in ('cnn','lstm','bilstm','no_attention') else None
        self.head=nn.Sequential(nn.Linear(dim,128),nn.ReLU(),nn.Dropout(dropout),nn.Linear(128,classes))
    def forward(self,x,return_attention=False):
        if self.cnn is not None: x=self.cnn(x.transpose(1,2)).transpose(1,2)
        if self.rnn is not None: x,_=self.rnn(x)
        a=torch.softmax(self.att(x).squeeze(-1),dim=1) if self.att is not None else torch.ones_like(x[:,:,0])/x.shape[1]
        logits=self.head((x*a.unsqueeze(-1)).sum(1))
        return (logits,a) if return_attention else logits
