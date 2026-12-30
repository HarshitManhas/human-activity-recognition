"""Train a common motion encoder, compare sequence heads and save predictions."""
from data_kth import ACTIONS, NAMES, STEPS, PEOPLE, build_dataset
# %% setup
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report

SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
METHODS = ['Mean CNN','RNN','LSTM','Transformer','Mamba','Video attention']
OUT = Path('results')
CNN_EPOCHS, HEAD_EPOCHS = 10, 14
SIZES = [16,24,40]

def partition(x,meta,split):
    ids = np.flatnonzero(meta.split.to_numpy()==split)
    labels = torch.tensor([ACTIONS.index(a) for a in meta.action.iloc[ids]])
    return torch.from_numpy(x[ids]).float(), labels

# %% visual
class MotionCNN(nn.Module):
    """One encoder shared by all 12 timesteps and all temporal classifiers."""
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in zip([3]+SIZES,SIZES):
            layers.extend([nn.Conv2d(a,b,3,2,1,bias=False), nn.BatchNorm2d(b), nn.SiLU()])
        self.conv = nn.Sequential(*layers)
        self.linear = nn.Linear(2*SIZES[-1],len(ACTIONS))

    def encode(self,x):
        batch,steps = x.shape[:2]
        h = self.conv(x.flatten(0,1))
        return h.reshape(batch,steps,*h.shape[1:])

    def forward(self,x):
        return self.linear(pool(self.encode(x)).mean(1))

def pool(z):
    return torch.cat([z.mean((-1,-2)), z.amax((-1,-2))],-1)

def augment(x):
    # Horizontal flips reverse the sign of the x component of optical flow.
    x = x.clone()
    flip = torch.rand(len(x))<.5
    x[flip] = x[flip].flip(-1)
    x[flip,:,1] *= -1
    return x

# %% mamba
class MambaBlock(nn.Module):
    def __init__(self, d, n=8):
        super().__init__()
        h = 2*d
        self.norm = nn.LayerNorm(d)
        self.project = nn.Linear(d,2*h)
        self.conv = nn.Conv1d(h,h,4,padding=3,groups=h)
        self.select = nn.Linear(h,2*n+2,bias=False)
        self.step = nn.Linear(2,h)
        nn.init.constant_(self.step.bias,-3.)
        self.logA = nn.Parameter(torch.arange(1,n+1.).log().repeat(h,1))
        self.skip = nn.Parameter(torch.ones(h))
        self.out = nn.Linear(h,d)

    def forward(self,x):
        u, gate = self.project(self.norm(x)).chunk(2,-1)
        u = F.silu(self.conv(u.transpose(1,2))[:,:,:x.size(1)].transpose(1,2))
        n = self.logA.size(1)
        r,b,c = self.select(u).split([2,n,n],-1)
        dt = F.softplus(self.step(r))
        A = -self.logA.exp()
        state = u.new_zeros(len(x),u.size(-1),n)
        outputs = []
        for t in range(x.size(1)):
            delta = dt[:,t,:,None]
            state = (delta*A).exp()*state + delta*u[:,t,:,None]*b[:,t,None,:]
            outputs.append((state*c[:,t,None,:]).sum(-1))
        y = torch.stack(outputs,1) + self.skip*u
        return x + self.out(y*F.silu(gate))

# %% heads
class ActionHead(nn.Module):
    def __init__(self,kind,width=48):
        super().__init__()
        self.kind = kind
        self.project = nn.Sequential(nn.LayerNorm(80),nn.Linear(80,width))
        if kind in ['RNN','LSTM']:
            self.core = getattr(nn,kind)(width,width,batch_first=True)
        elif kind == 'Mamba':
            self.core = MambaBlock(width,n=6)
        elif kind in ['Transformer','Video attention']:
            n = STEPS if kind=='Transformer' else 4*STEPS
            self.pos = nn.Parameter(.02*torch.randn(1,n,width))
            self.core = nn.TransformerEncoderLayer(width,4,width*2,dropout=.15,
                                                   activation='gelu',batch_first=True)
        else:
            raise ValueError(kind)
        self.classify = nn.Sequential(nn.LayerNorm(width),nn.Dropout(.15),nn.Linear(width,len(ACTIONS)))

    def forward(self,z):
        if self.kind=='Video attention':
            # Four local tokens per step. Each joins local mean and max features.
            h = z.flatten(0,1)
            tiles = torch.cat([F.adaptive_avg_pool2d(h,2),F.adaptive_max_pool2d(h,2)],1)
            seq = tiles.permute(0,2,3,1).reshape(len(z),4*STEPS,80)
        else:
            seq = pool(z)
        seq = self.project(seq)
        if self.kind in ('RNN','LSTM'):
            seq,_ = self.core(seq)
        elif self.kind=='Mamba':
            seq = self.core(seq)
        else:
            seq = self.core(seq+self.pos)
        return self.classify(seq.mean(1))

# %% fit
def scores(y,pred):
    return accuracy_score(y,pred),f1_score(y,pred,average='macro',labels=range(6),zero_division=0)

@torch.no_grad()
def forward_batches(net,x,encode=False):
    net.eval()
    fn = net.encode if encode else net
    return torch.cat([fn(b.to(DEVICE)).cpu() for b in x.split(48)])

def train_net(kind,fit,valid):
    torch.manual_seed(SEED)
    generator=torch.Generator().manual_seed(SEED)
    cnn = kind=='Mean CNN'
    model = (MotionCNN() if cnn else ActionHead(kind)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    epochs = CNN_EPOCHS if cnn else HEAD_EPOCHS
    x,y=fit
    vx,vy=valid
    best=(-1.,-float('inf'))
    log=[]
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        total=0.
        model.train()
        for idx in torch.randperm(len(x),generator=generator).split(32 if cnn else 64):
            xb=augment(x[idx]) if cnn else x[idx]
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(xb.to(DEVICE)),y[idx].to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total+=loss.item()*len(idx)
        logits=forward_batches(model,vx)
        acc,f1=scores(vy.numpy(),logits.argmax(1).numpy())
        val_loss=F.cross_entropy(logits,vy).item()
        log.append([kind,epoch,total/len(x),val_loss,acc,f1])
        if (f1,-val_loss)>best:
            best=(f1,-val_loss)
            weights={k:w.detach().cpu().clone() for k,w in model.state_dict().items()}
            best_epoch=epoch
    model.load_state_dict(weights)
    print(f'{kind:16} epoch {best_epoch:2} | validation macro F1 {best[0]:.3f}',flush=True)
    return model.eval(),weights,log,[kind,best_epoch,best[0],-best[1],time.perf_counter()-start,
                                    sum(p.numel() for p in model.parameters())]

def train(x,meta):
    OUT.mkdir(exist_ok=True)
    meta.to_csv(OUT/'clip_index.csv',index=False)
    tr,va=[partition(x,meta,split) for split in ('train','validation')]
    cnn,weights,history,row=train_net('Mean CNN',tr,va)
    validation=[row]
    states={'Mean CNN':weights}
    frozen_tr=(forward_batches(cnn,tr[0],True),tr[1])
    frozen_va=(forward_batches(cnn,va[0],True),va[1])
    for kind in METHODS[1:]:
        head,state,log,row=train_net(kind,frozen_tr,frozen_va)
        states[kind]=state
        validation.append(row)
        history.extend(log)
    val=pd.DataFrame(validation,columns=['model','epoch','macro_f1','cross_entropy','seconds','module_parameters'])
    val.to_csv(OUT/'validation.csv',index=False)
    winner=val.sort_values(['macro_f1','cross_entropy'],ascending=[False,True]).model.iloc[0]
    hist=pd.DataFrame(history,columns=['model','epoch','train_loss','val_loss','accuracy','macro_f1'])
    hist.to_csv(OUT/'history.csv',index=False)
    config=dict(selected=winner,actions=ACTIONS,subjects=PEOPLE,steps=STEPS,seed=SEED,
                cnn_epochs=CNN_EPOCHS,head_epochs=HEAD_EPOCHS,torch=str(torch.__version__),device=str(DEVICE))
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    torch.save(states,OUT/'activity.pt')
    return val,hist,winner

# %% evaluation
class Recognizer:
    def __init__(self,folder=OUT):
        config=json.loads((Path(folder)/'config.json').read_text())
        self.selected=config['selected']
        states=torch.load(Path(folder)/'activity.pt',map_location='cpu',weights_only=True)
        self.models={}
        for k in METHODS:
            model=MotionCNN() if k=='Mean CNN' else ActionHead(k)
            model.load_state_dict(states[k])
            self.models[k]=model.to(DEVICE).eval()

    @torch.no_grad()
    def predict(self,x):
        cnn=self.models['Mean CNN']
        z=forward_batches(cnn,x,True)
        probs={}
        for name,model in self.models.items():
            if name=='Mean CNN':
                logits=cnn.linear(pool(z).mean(1).to(DEVICE)).cpu()
            else:
                logits=forward_batches(model,z)
            probs[name]=logits.softmax(1).numpy()
        return probs

def evaluate(x,meta):
    tx,y=partition(x,meta,'test')
    inference=Recognizer()
    probs=inference.predict(tx)
    test=meta.loc[meta.split=='test'].reset_index(drop=True).copy()
    y=y.numpy()
    matrices={}
    records=[]
    for kind,p in probs.items():
        pred=p.argmax(1)
        test[kind]=[ACTIONS[i] for i in pred]
        acc,f1=scores(y,pred)
        matrices[kind]=confusion_matrix(y,pred,labels=range(6))
        top2=(p.argsort(1)[:,-2:]==y[:,None]).any(1).mean()
        records.append([kind,acc,f1,top2,int((pred==y).sum()),len(y)])
    metrics=pd.DataFrame(records,columns=['model','accuracy','macro_f1','top2','correct','count'])
    metrics.to_csv(OUT/'metrics.csv',index=False)
    test.to_csv(OUT/'predictions.csv',index=False)
    np.savez_compressed(OUT/'probabilities.npz',**probs)
    pick=inference.selected
    report=classification_report(y,probs[pick].argmax(1),target_names=NAMES,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(OUT/'per_class.csv')
    return metrics,matrices,test,probs

# %% charts
def plot_results(history,matrices,selected):
    import matplotlib.pyplot as plt
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for kind,g in history.groupby('model',sort=False):
        a.plot(g.epoch,g.macro_f1,label=kind,marker='.',lw=1.6)
    a.set(xlabel='Epoch',ylabel='Macro F1',title='Validation across eight people',ylim=(0,1.02))
    a.legend(fontsize=8,ncol=2)
    m=matrices[selected]
    b.imshow(m,cmap='BuGn')
    for row in range(6):
        for col in range(6):
            b.text(col,row,str(m[row,col]),ha='center',va='center',
                   color='white' if m[row,col]>m.max()*.55 else '#172b42')
    b.set(xticks=range(6),yticks=range(6),yticklabels=NAMES,xlabel='Prediction',ylabel='True action',
          title=selected+' · held-out clip counts')
    b.set_xticklabels(NAMES,rotation=30,ha='right')
    fig.savefig(OUT/'comparison.png',dpi=155,bbox_inches='tight')
    plt.show()

# %% cli
if __name__=='__main__':
    x,meta=build_dataset()
    val,history,winner=train(x,meta)
    print('Validation selection:',winner)
    metrics,matrices,test,probs=evaluate(x,meta)
    print(metrics.round(4).to_string(index=False))
    plot_results(history,matrices,winner)
