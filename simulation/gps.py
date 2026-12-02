import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Lasso
from .data import DOSES
from .functional import design

def linear_gaussian(z, full, evals):
    x = z[full, :-1]
    center = x.mean(0)
    scale = x.std(0)
    def design(value):
        return np.column_stack((np.ones(len(value)), (value[:, :-1] - center) / scale))
    features = design(z[full])
    a = z[full, -1]
    coefficients = np.linalg.lstsq(features, a, rcond=None)[0]
    sd = np.sqrt(np.mean((a - features @ coefficients) ** 2))
    prediction = np.array([norm.pdf((value[:, -1] - design(value) @ coefficients) / sd) / sd for value in evals])
    return prediction, dict(params=len(coefficients) + 1)

def multi_gps(z,split,evals):
    # Colangelo-Lee MultiGPS: Gaussian-kernel responses, estimated by sparse series regression.
    tr,va,full=split
    def prepare(idx):
        poly=PolynomialFeatures(2,include_bias=False)
        f=poly.fit_transform(z[idx,:-1]-z[idx,:-1].mean(0)); m=f.mean(0); sd=f.std(0).clip(.01)
        return (f-m)/sd,lambda x:(poly.transform(x-z[idx,:-1].mean(0))-m)/sd
    x,transform=prepare(tr); v=transform(z[va,:-1])
    best=(np.inf,)
    # Use a fixed validation proxy for f(a|x) across training bandwidth candidates.
    def target(a,h):return norm.pdf((a[:,None]-DOSES)/h)/h
    scale=z[tr,-1].std(); gold=target(z[va,-1],.2*scale)
    def fit(xx,yy,pen,vv):
        return np.column_stack([Lasso(alpha=pen,max_iter=3000,tol=1e-6).fit(xx,j).predict(vv) for j in yy.T])
    for ha in (.16,.28,.48):
        yy=target(z[tr,-1],ha*scale)
        for pen in (.002,.008,.025):
            best=min(best,(np.mean((fit(x,yy,pen,v)-gold)**2),ha,pen))
    loss,ha,pen=best
    x,f=prepare(full); yy=target(z[full,-1],ha*z[full,-1].std())
    return fit(x,yy,pen,f(evals[0][:,:-1])).T,dict(val=loss,ha=ha,penalty=pen)

def kernel_density(z,indices,evals):
    tr,va,full=indices
    x=z[tr,:-1];center=x.mean(0);scale=x.std(0)
    xs=(x-center)/scale;vv=(z[va,:-1]-center)/scale
    a=z[tr,-1];ac=(a-a.mean())/a.std()
    strength=np.maximum(abs(xs.T@ac),abs(xs.T@(ac**2-1)))
    columns=[np.argsort(strength)[-top:] for top in (2,5,10)]
    hxs=(.35,.7,1.4,2.8);has=np.array([.16,.28,.48])*a.std()
    loss=np.zeros((3,4,3))
    for start in range(0,len(va),256):
        stop=min(start+256,len(va))
        residual=z[va[start:stop],-1,None]-a
        # These kernels do not depend on the covariate bandwidth or selected dimensions.
        kernels=np.exp(-.5*(residual[None]/has[:,None,None])**2)/(np.sqrt(2*np.pi)*has[:,None,None])
        for k,cols in enumerate(columns):
            dist=cdist(vv[start:stop,cols],xs[:,cols],'sqeuclidean')
            dist-=dist.min(1,keepdims=True)
            for j,hx in enumerate(hxs):
                weight=np.exp(-dist/(2*hx**2));weight/=weight.sum(1,keepdims=True)
                dens=np.einsum('in,kin->ki',weight,kernels,optimize=False)
                loss[k,j]+=-np.log(dens.clip(1e-300)).sum(1)
    trials=[(loss[k,j,l]/len(va),top,hx,ha) for k,top in enumerate((2,5,10))
            for j,hx in enumerate(hxs) for l,ha in enumerate((.16,.28,.48))]
    value,top,hx,ha=min(trials)
    x=z[full,:-1];center=x.mean(0);scale=x.std(0);xs=(x-center)/scale
    a=z[full,-1];ac=(a-a.mean())/a.std()
    strength=np.maximum(abs(xs.T@ac),abs(xs.T@(ac**2-1)))
    cols=np.argsort(strength)[-top:];xs=xs[:,cols]
    width=ha*a.std();kernels=norm.pdf((DOSES[:,None]-a)/width)/width
    pred=[]
    for start in range(0,len(evals[0]),256):
        vv=(evals[0][start:start+256,cols]-center[cols])/scale[cols]
        dist=cdist(vv,xs,'sqeuclidean');dist-=dist.min(1,keepdims=True)
        weight=np.exp(-dist/(2*hx**2));weight/=weight.sum(1,keepdims=True)
        pred.append(kernels@weight.T)
    return np.concatenate(pred,axis=1),dict(val=float(value),conditioning_dimensions=int(top),hx=hx,ha=width)

def spline_gaussian(z,split,evals):
    tr,va,full=split
    def fit(indices,knots,penalty):
        f,transformer=design(z[indices,:10],knots)
        k=f.shape[1]
        def objective(par):
            mu,eta=f@par[:k],f@par[k:]
            sd=np.logaddexp(0,eta)+.001
            resid=(mu-z[indices,-1])/sd
            value=np.mean(np.log(sd)+.5*resid**2)+.5*penalty*(par@par)/len(indices)
            gradient=np.r_[f.T@(resid/sd),f.T@((1-resid**2)*expit(eta)/sd)]
            return value,(gradient+penalty*par)/len(indices)
        result=minimize(objective,np.zeros(2*k),jac=True,method='L-BFGS-B',options=dict(maxiter=180,ftol=1e-8))
        if not result.success:
            result=minimize(objective,result.x,jac=True,method='L-BFGS-B',options=dict(maxiter=3000,ftol=1e-9))
        def predict(raw):
            features=design(raw[:,:10],knots,transformer)[0]
            sd=np.logaddexp(0,features@result.x[k:])+.001
            return norm.pdf((raw[:,-1]-features@result.x[:k])/sd)/sd
        return predict
    trials=[]
    for knots in (0,3,5):
        for penalty in (1.,20.,100.):
            prediction=fit(tr,knots,penalty)(z[va])
            trials.append((-np.log(prediction.clip(1e-300)).mean(),knots,penalty))
    loss,knots,penalty=min(trials)
    predict=fit(full,knots,penalty)
    return np.array([predict(raw) for raw in evals]),dict(knots=knots,penalty=penalty)


def fit_gps(z,split,evals):
    return np.stack((linear_gaussian(z,split[2],evals)[0],
                     spline_gaussian(z,split,evals)[0],
                     kernel_density(z,split,evals)[0],
                     multi_gps(z,split,evals)[0]))
