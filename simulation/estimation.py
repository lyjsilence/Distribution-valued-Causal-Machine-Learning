import numpy as np
from scipy.linalg import cho_factor,cho_solve
from sklearn.isotonic import isotonic_regression
from .data import DOSES
from .functional import space,design
from .training import hidden_features
from .oracle import cdf_scores


def kernel(h,a,observed):
    value=(observed-a)/h
    return .75*np.maximum(0,1-value**2)/h


def weights(z,full,heldout,density):
    h=z[full,-1].std()*len(full)**(-.2)
    return np.array([kernel(h,a,z[heldout,-1]) for a in DOSES])/np.maximum(density,.01)


def functional_scores(coefficients,empirical):
    m=empirical.shape[1];edges=np.arange(m+1)/m
    value=np.zeros((4,3))
    for j,(lo,hi) in enumerate(((0.,1.),(0.,.1),(.9,1.))):
        step=np.maximum(0,np.minimum(hi,edges[1:])-np.maximum(lo,edges[:-1]))/(hi-lo)
        value[j]=empirical@step
        for v,coef in coefficients:
            anti=space(v,m).spline.antiderivative()
            value[j]+=coef@(anti(hi)-anti(lo))/(hi-lo)
    index=np.searchsorted(edges[1:],[.1,.9],side='left').clip(0,m-1)
    value[3]=empirical[:,index[1]]-empirical[:,index[0]]
    for v,coef in coefficients:
        value[3]+=coef@(space(v,m).evaluate([.9])[0]-space(v,m).evaluate([.1])[0])
    return value


def empirical_cdf(y,grid):
    return np.stack([np.searchsorted(row,grid,side='right') for row in y])/y.shape[1]


def fit_cdf(z,y,full,feature_model):
    features,transform=design(z[full],5)
    hidden=np.concatenate([hidden_features(feature_model,part) for part in np.array_split(z[full],max(1,len(full)//1024))])
    features=np.column_stack((features,hidden))
    center=features.mean(0);scale=features.std(0).clip(.01);center[0]=0;scale[0]=1
    features=(features-center)/scale
    grid=np.linspace(-6,8,1401)
    target=empirical_cdf(y[full],grid)
    penalty=np.eye(features.shape[1])*10;penalty[0,0]=0
    coef=cho_solve(cho_factor(features.T@features+penalty),features.T@target)
    return dict(coefficients=coef,transform=transform,center=center,scale=scale,grid=grid)


def cdf_contribution(saved,feature_model,z,y,heldout,ww):
    grid=saved['grid'];contribution=np.zeros((3,len(grid)))
    for start in range(0,len(heldout),512):
        rows=heldout[start:start+512]
        observed=empirical_cdf(y[rows],grid)
        for ai,a in enumerate(DOSES):
            raw=z[rows].copy();raw[:,-1]=a
            features=design(raw,5,saved['transform'])[0]
            features=(np.column_stack((features,hidden_features(feature_model,raw)))-saved['center'])/saved['scale']
            mu=np.clip(features@saved['coefficients'],0,1)
            contribution[ai]+=(mu+ww[ai,start:start+len(rows),None]*(observed-mu)).sum(0)/len(z)
    return contribution


def project_cdf(raw):
    result=[]
    for row in raw:
        value=np.clip(row,0,1);value[0]=0;value[-1]=1
        result.append(isotonic_regression(value))
    return np.array(result)


def population_scores(raw,grid):
    return np.stack([cdf_scores(row,grid) for row in project_cdf(raw)],axis=1)


def policies(scores,parameters):
    t=DOSES+.5;costs=parameters[:,:1]*t+parameters[:,1:]*t*t
    values=scores[...,None,:]-costs
    tolerance=1e-10*np.maximum(1,np.max(abs(scores),axis=(-2,-1)))[...,None,None,None]
    return np.argmax(values>=values.max(-1,keepdims=True)-tolerance,axis=-1)


def policy_regret(estimates,truth,parameters):
    actions=policies(estimates,parameters)
    t=DOSES+.5;costs=parameters[:,:1]*t+parameters[:,1:]*t*t
    values=truth[...,None,:]-costs
    result=np.empty((*truth.shape[:2],2,2,len(parameters)))
    for objective in range(2):
        for method in range(2):
            selected=np.take_along_axis(values[:,:,objective],actions[:,:,method,:,None],axis=-1)[...,0]
            result[:,:,objective,method]=np.maximum(0,values[:,:,objective].max(-1)-selected)
    return result,actions
