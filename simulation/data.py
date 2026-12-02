from functools import lru_cache
import numpy as np
from scipy.stats import beta,norm
from sklearn.model_selection import KFold

DOSES=np.array([-.5,0.,.5])
MEANS=np.repeat(np.arange(-2,3),2)
CONTRASTS=((1,0),(2,0),(2,1))
GRIDS=(np.array([.5,.75,.9,.95,.99]),np.array([.01,.05,.1,.25,.5]),np.array([.1,.3,.5,.7,.9]))


@lru_cache(None)
def beta_table():
    u=np.linspace(0,1,16385)
    return np.array([beta.ppf(u,k/10,k/10) for k in range(1,6)])


def outcome_weights(x):
    value=np.exp(x[:,::2]*x[:,1::2])
    return value/value.sum(1,keepdims=True)


def mixture_quantile(weights,u):
    table=beta_table()
    if u.ndim==1:
        return weights@np.array([np.interp(u,np.linspace(0,1,len(b)),b) for b in table])
    pos=u*16384;index=np.minimum(pos.astype(int),16383);fraction=pos-index
    return sum(weights[:,j,None]*(b[index]+fraction*(b[index+1]-b[index])) for j,b in enumerate(table))


def interaction(x):
    z=x-MEANS
    return (z[:,::2]*z[:,1::2]).sum(1)/np.sqrt(5)


def perturbation(case,u):
    if case=='dispersion':return np.sqrt(3)*(2*u-1)
    if case=='upper_tail':return np.sqrt(12)*np.maximum(u-.75,0)/.25
    return -np.sqrt(12)*np.maximum(.25-u,0)/.25


def sample(rep,n=50000,m=100):
    streams=[np.random.default_rng(s) for s in np.random.SeedSequence(921000+rep).spawn(5)]
    x=streams[0].normal(size=(n,10))+MEANS
    innovation=streams[1].normal(size=n);component=streams[2].random(n)<.2
    a=.1*x.sum(1)+np.logaddexp(0,.05*x.sum(1))*(np.sqrt(7/16)*innovation+np.where(component,1.5,-.375))
    u=streams[3].uniform(size=(n,m));noise=streams[4].normal(0,.05,size=(n,m))
    return np.column_stack((x,a)),u,mixture_quantile(outcome_weights(x),u),noise


def inputs(rep,n=50000):
    streams=[np.random.default_rng(s) for s in np.random.SeedSequence(921000+rep).spawn(5)]
    x=streams[0].normal(size=(n,10))+MEANS
    innovation=streams[1].normal(size=n);component=streams[2].random(n)<.2
    a=.1*x.sum(1)+np.logaddexp(0,.05*x.sum(1))*(np.sqrt(7/16)*innovation+np.where(component,1.5,-.375))
    return np.column_stack((x,a))


def outcome(z,u,base,noise,case='original'):
    a=z[:,-1]
    y=(a.mean()+np.exp(a))[:,None]*base if case=='original' else base+np.logaddexp(0,a)[:,None]*perturbation(case,u)
    return np.sort(y+.15*a[:,None]*interaction(z[:,:-1])[:,None]+noise,axis=1)


def folds(rep,n=50000):
    seed=921000+rep
    for fold,(full,heldout) in enumerate(KFold(2,shuffle=True,random_state=seed+3000).split(np.arange(n))):
        order=np.random.default_rng(seed+5000+fold).permutation(full)
        yield (order[n//10:],order[:n//10],full),heldout


def density(x,a):
    mean=.1*x.sum(1);sd=np.logaddexp(0,.05*x.sum(1));width=np.sqrt(7/16)*sd
    return (.8*norm.pdf((a-mean+.375*sd)/width)+.2*norm.pdf((a-mean-1.5*sd)/width))/width


def quadrature(order=8):
    x,w=np.polynomial.legendre.leggauss(order)
    tail=np.array([1e-6,1e-5,1e-4,1e-3])
    edges=np.unique(np.r_[np.arange(101)/100,tail,1-tail])
    q=np.concatenate([(a+b)/2+(b-a)*x/2 for a,b in zip(edges[:-1],edges[1:])])
    weights=np.concatenate([(b-a)*w/2 for a,b in zip(edges[:-1],edges[1:])])
    return q,weights
