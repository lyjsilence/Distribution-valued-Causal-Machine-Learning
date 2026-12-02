from copy import deepcopy
import numpy as np
import torch
from .functional import BASES,space
from .models import CoefficientNet,Regressor,flow


def predict(model,z,device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.tensor(x,dtype=torch.float32,device=device)) for x in np.array_split(z,max(1,len(z)//1024))]).cpu().numpy()


def fit_nfr(z,y,split,seed,device='cuda',epochs=240):
    tr,va,full=split
    center=z[tr].mean(0);scale=z[tr].std(0).clip(.01)
    location=float(y[tr].mean());yscale=max(float(y[tr].std()),.01)
    x=torch.tensor((z-center)/scale,dtype=torch.float32,device=device)
    means=y.mean(1);constant=np.mean(y*y,axis=1)
    best=None
    for v in BASES:
        s=space(v,y.shape[1]);c=(y@s.H-location*s.integral)/yscale
        target=c@s.W
        residual=(constant-2*location*means+location**2)/yscale**2-np.sum(target*target,axis=1)
        initial=s.monotone_initial(c[tr].mean(0))
        tt=torch.tensor(target,dtype=torch.float32,device=device)
        rr=torch.tensor(residual.clip(0),dtype=torch.float32,device=device)
        chol=torch.tensor(s.L,dtype=torch.float32,device=device)
        for rate in (.003,.001):
            torch.manual_seed(seed)
            model=CoefficientNet(v,True,initial).to(device)
            optimizer=torch.optim.Adam(model.parameters(),lr=rate,weight_decay=.001)
            generator=torch.Generator(device=device).manual_seed(seed+900)
            best_loss=np.inf;substantive=np.inf;last=0
            for epoch in range(1,epochs+1):
                for group in optimizer.param_groups:group['lr']=max(rate*.1,rate*.5**((epoch-1)//32))
                model.train()
                order=torch.randperm(len(tr),device=device,generator=generator)
                for ids in order.split(128):
                    idx=tr[ids.cpu().numpy()]
                    optimizer.zero_grad()
                    loss=((model(x[idx])@chol-tt[idx]).square().sum(1)+rr[idx]).mean()
                    loss.backward();optimizer.step()
                model.eval()
                with torch.no_grad():
                    loss=sum(float(((model(x[idx])@chol-tt[idx]).square().sum(1)+rr[idx]).sum()) for idx in np.array_split(va,max(1,len(va)//512)))/len(va)
                if loss<best_loss:
                    best_loss=loss;state=deepcopy(model.state_dict())
                if loss<substantive-.001:substantive=loss;last=epoch
                if epoch>=40 and epoch-last>=22:break
            key=(best_loss,v,-rate)
            if best is None or key<best[0]:
                best=key,dict(state=state,v=v,center=center,scale=scale,location=location,yscale=yscale,rate=rate)
    return best[1]


def load_nfr(saved,device='cpu'):
    model=CoefficientNet(saved['v']).to(device)
    state=saved.get('state')
    if state is None:state={**saved['parameters'],**saved['buffers']}
    model.load_state_dict(state)
    return model.eval()


def nfr_coefficients(saved,model,z,device):
    return (predict(model,(z-saved['center'])/saved['scale'],device)*saved['yscale']+saved['location']).astype(float)


def fit_cnf(z,split,seed,device='cuda',epochs=240):
    tr,va,full=split
    center=z[tr].mean(0);scale=z[tr].std(0).clip(.01)
    center[-1]=0;scale[-1]=1
    x=torch.tensor((z-center)/scale,dtype=torch.float32,device=device)
    def optimize(indices,select,limit):
        torch.manual_seed(seed);model=flow().to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=.001)
        generator=torch.Generator(device=device).manual_seed(seed+900)
        best=np.inf;substantive=np.inf;last=0;best_epoch=1
        for epoch in range(1,limit+1):
            for group in optimizer.param_groups:group['lr']=max(.0003,.003*.5**((epoch-1)//32))
            model.train()
            order=torch.randperm(len(indices),device=device,generator=generator)
            for ids in order.split(128):
                optimizer.zero_grad();lp,penalty=model(x[indices[ids.cpu().numpy()]],steps=4)
                loss=-lp.mean()+.02*penalty;loss.backward();optimizer.step()
            if select:
                model.eval()
                with torch.no_grad():loss=sum(float(-model(x[i],steps=4)[0].sum()) for i in np.array_split(va,max(1,len(va)//512)))/len(va)
                if loss<best:best=loss;best_epoch=epoch
                if loss<substantive-.002:substantive=loss;last=epoch
                if epoch>=72 and epoch-last>=32:break
        return model,best_epoch
    _,best_epoch=optimize(tr,True,epochs)
    model,_=optimize(full,False,best_epoch)
    return dict(state=model.cpu().state_dict(),center=center,scale=scale,steps=4,width=32)


def load_cnf(saved,device='cpu'):
    model=flow(saved.get('width',saved.get('config',{}).get('width',32))).to(device)
    state=saved.get('state')
    if state is None:state={**saved['parameters'],**saved['buffers']}
    model.load_state_dict(state)
    return model.eval()


def cnf_density(saved,model,z,device='cpu'):
    x=(z-saved['center'])/saved['scale']
    with torch.no_grad():
        value=torch.cat([model(torch.tensor(b,dtype=torch.float32,device=device),steps=4)[0] for b in np.array_split(x,max(1,len(x)//1024))])
    return np.exp(value.cpu().numpy()[:,0]).astype(float)


def fit_features(z,y,split,seed,device='cuda',epochs=240):
    tr,va,full=split;q=y[:,np.arange(10,100,10)-1]
    center=z[tr].mean(0);scale=z[tr].std(0).clip(.01)
    mean=q[tr].mean(0);sd=max(float(q[tr].std()),.01)
    x=torch.tensor((z-center)/scale,dtype=torch.float32,device=device)
    target=torch.tensor((q-mean)/sd,dtype=torch.float32,device=device)
    def optimize(indices,select,limit):
        torch.manual_seed(seed);model=Regressor('Multi',np.arange(1,10)/10,64).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=.001)
        generator=torch.Generator(device=device).manual_seed(seed+900)
        best=np.inf;substantive=np.inf;last=0;best_epoch=1
        for epoch in range(1,limit+1):
            for group in optimizer.param_groups:group['lr']=max(.0003,.003*.5**((epoch-1)//32))
            model.train();order=torch.randperm(len(indices),device=device,generator=generator)
            for ids in order.split(128):
                idx=indices[ids.cpu().numpy()];optimizer.zero_grad()
                loss=(model(x[idx])-target[idx]).square().mean();loss.backward();optimizer.step()
            if select:
                model.eval()
                with torch.no_grad():loss=float((model(x[va])-target[va]).square().mean())
                if loss<best:best=loss;best_epoch=epoch
                if loss<substantive-.001:substantive=loss;last=epoch
                if epoch>=40 and epoch-last>=22:break
        return model,best_epoch
    _,best_epoch=optimize(tr,True,epochs)
    model,_=optimize(full,False,best_epoch)
    return dict(parameters={k:v[:,None].detach().cpu() for k,v in model.named_parameters()},center=center,scale=scale)


def hidden_features(saved,raw):
    parameters={k:v[:,0].detach() for k,v in saved['parameters'].items()}
    x=torch.tensor((raw-saved['center'])/saved['scale'],dtype=torch.float32)
    groups=parameters['weight.0'].shape[0]
    with torch.no_grad():
        value=x.unsqueeze(0).expand(groups,-1,-1)
        for layer in (0,1):
            value=torch.baddbmm(parameters[f'bias.{layer}'],value,parameters[f'weight.{layer}'])
            centered=value-value.mean(-1,keepdim=True)
            value=value+parameters[f'scale.{layer}']*centered/(value.std(-1,keepdim=True)+1e-6)+parameters[f'shift.{layer}']
            value=value.relu()
    return value.transpose(0,1).reshape(len(raw),-1).numpy().astype(float)
