import numpy as np
import torch
from scipy.special import ndtr
from .data import DOSES,beta_table,outcome_weights,interaction,perturbation


def conditional_reference(x,mean_a,q,case='original',device='cuda'):
    table=beta_table();u=(np.arange(16384)+.5)/16384
    latent=torch.tensor(outcome_weights(x),dtype=torch.float64,device=device)@torch.tensor((table[:,:-1]+table[:,1:])/2,dtype=torch.float64,device=device)
    curves=[]
    for a in DOSES:
        lam=np.logaddexp(0,a)
        if case=='original':
            width=mean_a+np.exp(a);low=0;values=width*latent;resolution=4096
        else:
            values=latent+lam*torch.tensor(perturbation(case,u),dtype=torch.float64,device=device)
            if case=='dispersion':low=-lam*np.sqrt(3);width=1+2*lam*np.sqrt(3)
            elif case=='upper_tail':low=0;width=1+lam*np.sqrt(12)
            else:low=-lam*np.sqrt(12);width=1+lam*np.sqrt(12)
            resolution=8192
        position=((values-low)/width*resolution).clamp(0,resolution)
        index=position.long();fraction=position-index
        mass=torch.zeros((len(x),resolution+1),dtype=torch.float64,device=device)
        mass.scatter_add_(1,index,1-fraction)
        mass.scatter_add_(1,(index+1).clamp(max=resolution),fraction)
        mass/=position.shape[1]
        dy=width/resolution;radius=int(np.ceil(.45/dy));k=np.arange(-radius,radius+1)
        noise=ndtr((k+.5)*dy/.05)-ndtr((k-.5)*dy/.05);noise/=noise.sum()
        length=mass.shape[1]+len(noise)-1;fft_length=1<<(length-1).bit_length()
        spectrum=torch.fft.rfft(torch.tensor(noise,dtype=torch.float64,device=device),n=fft_length)
        observed=torch.fft.irfft(torch.fft.rfft(mass,n=fft_length)*spectrum,n=fft_length)[:,:length].clamp(min=0)
        cdf=(observed/observed.sum(1,keepdim=True)).cumsum(1).contiguous()
        grid=low+(torch.arange(length,dtype=torch.float64,device=device)-radius+.5)*dy
        points=torch.tensor(q,dtype=torch.float64,device=device).expand(len(x),-1).contiguous()
        idx=torch.searchsorted(cdf,points).clamp(1,length-1)
        lo=torch.gather(cdf,1,idx-1);hi=torch.gather(cdf,1,idx)
        fraction=torch.where(hi>lo,(points-lo)/(hi-lo),torch.zeros_like(lo))
        value=grid[idx-1]+fraction*(grid[idx]-grid[idx-1])
        curves.append(value.cpu().numpy()+.15*a*interaction(x)[:,None])
    return np.array(curves)


def reconstruct(points,knots,mean,q):
    curve=np.stack([np.interp(q,knots,row) for row in points])
    edges=np.r_[0,knots,1]
    augmented=np.column_stack((points[:,0],points,points[:,-1]))
    integral=np.trapz(augmented,edges,axis=1)
    index=np.searchsorted(edges[1:],q,side='left').clip(0,len(edges)-2)
    relative=(q-edges[index])/(edges[index+1]-edges[index])
    tent=4*np.minimum(relative,1-relative)
    return curve+(mean-integral)[:,None]*tent


def inverse_cdf(cdf,grid,q):
    q=np.asarray(q,float)
    index=np.searchsorted(cdf,q,side='left').clip(1,len(grid)-1)
    lo,hi=cdf[index-1],cdf[index]
    fraction=np.divide(q-lo,hi-lo,out=np.zeros_like(q),where=hi>lo)
    return grid[index-1]+fraction*(grid[index]-grid[index-1])


def cdf_scores(cdf,grid):
    mean=grid[0]+np.trapz(1-cdf,grid)
    q10,q90=inverse_cdf(cdf,grid,[.1,.9])
    below=np.r_[grid[grid<q10],q10]
    above=np.r_[q90,grid[grid>q90]]
    lower=q10-10*np.trapz(np.interp(below,grid,cdf),below)
    upper=q90+10*np.trapz(1-np.interp(above,grid,cdf),above)
    return np.array([mean,lower,upper,q90-q10])
