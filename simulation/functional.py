from functools import lru_cache
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor,cho_solve,cholesky,solve_triangular
from scipy.optimize import lsq_linear
from sklearn.preprocessing import SplineTransformer

BASES=(5,9,15,25)

class Space:
    def __init__(self,v,m=100):
        self.v=v
        self.knots=np.r_[np.zeros(3),np.linspace(0,1,v-2),np.ones(3)]
        self.spline=BSpline(self.knots,np.eye(v),3,extrapolate=False)
        x,w=np.polynomial.legendre.leggauss(4)
        edges=np.unique(self.knots)
        q=np.concatenate([(a+b)/2+(b-a)*x/2 for a,b in zip(edges[:-1],edges[1:])])
        weights=np.concatenate([(b-a)*w/2 for a,b in zip(edges[:-1],edges[1:])])
        b=self.spline(q)
        self.G=b.T@(weights[:,None]*b)
        self.L=cholesky(self.G,lower=True)
        self.W=solve_triangular(self.L.T,np.eye(v),lower=False)
        primitive=self.spline.antiderivative()
        self.H=np.diff(primitive(np.linspace(0,1,m+1)),axis=0)
        self.integral=self.H.sum(0)
        np.testing.assert_allclose(self.H.sum(1),1/m,rtol=1e-12,atol=1e-14)

    def evaluate(self,q):return self.spline(np.asarray(q))

    

    def monotone_initial(self,c):
        prefix=np.tril(np.ones((self.v,self.v)))
        target=solve_triangular(self.L,c,lower=True)
        lower=np.r_[-np.inf,np.full(self.v-1,1e-5)]
        result=lsq_linear(self.L.T@prefix,target,bounds=(lower,np.full(self.v,np.inf)),tol=1e-12)
        if not result.success:raise RuntimeError('Mean-curve monotone initialization failed')
        return prefix@result.x

@lru_cache(None)
def space(v,m=100):
    return Space(v,m)

def design(z, knots, transformer=None):
    # Additive GAM, paired covariate interactions, and dose-by-covariate interactions.
    if knots == 0:
        return np.column_stack((np.ones(len(z)),z)), None
    pairs = z[:,:10:2]*z[:,1:10:2]
    v = np.column_stack((z,pairs))
    if transformer is None:
        transformer = SplineTransformer(n_knots=knots, degree=3, include_bias=False,
                                        extrapolation='linear').fit(v)
    b = transformer.transform(v)
    if z.shape[1] == 11:
        b = np.column_stack((b, b[:,:10*(knots+1)]*z[:, -1:]))
    return np.column_stack((np.ones(len(z)), z, b)), transformer

def feature_design(z,kind,knots,transformer=None,keep=None):
    if kind=='SPLINE':return (*design(z,knots,transformer),None)
    if kind in ('LFR','AFR'):
        if knots==0:return np.column_stack((np.ones(len(z)),z)),None,None
        if transformer is None:
            transformer=SplineTransformer(n_knots=knots,degree=3,include_bias=False,extrapolation='linear').fit(z)
        return np.column_stack((np.ones(len(z)),transformer.transform(z))),transformer,None
    if transformer is None:
        transformer=SplineTransformer(n_knots=knots,degree=3,include_bias=True,
            knots='quantile',extrapolation='linear').fit(z)
    raw=transformer.transform(z);width=knots+2
    if keep is None:keep=np.arange(raw.shape[1])%width!=0
    return np.column_stack((np.ones(len(z)),raw[:,keep])),transformer,keep

def fit_statistical(name,z,y,split):
    moments={v:y@space(v,y.shape[1]).H for v in BASES}
    constant=np.mean(y*y,axis=1)
    tr,va,full=split
    if name=='GCV':
        best=None
        for knots in (5,9):
            f,trans,keep=feature_design(z[full],name,knots)
            width=knots+2;diff=np.diff(np.eye(width),n=2,axis=0)[:,1:]
            penalty=np.zeros((f.shape[1],f.shape[1]));penalty[1:,1:]=np.kron(np.eye(11),diff.T@diff)
            gram=f.T@f;rhs=f.T@y[full];ysum=float(np.sum(y[full]**2));n=len(full)
            for strength in (.01,.1,1.,10.,100.,1000.):
                factor=cho_factor(gram+strength*penalty+1e-8*np.eye(len(gram)))
                coef=cho_solve(factor,rhs);df=np.trace(cho_solve(factor,gram))
                loss=(ysum-2*np.sum(coef*rhs)+np.sum(coef*(gram@coef)))/(n*y.shape[1])
                gcv=loss/(1-df/n)**2
                if best is None or gcv<best[0]:best=gcv,knots,strength,coef,trans,keep,df
        value,knots,strength,coef,trans,keep,df=best;v=y.shape[1];response='step'
        metadata=dict(knots=knots,penalty=strength,gcv=value,df=df,response_basis=100)
    else:
        configurations=(0,) if name=='LFR' else (3,5,7) if name=='AFR' else (0,3,5)
        strengths=(.1,1.,20.,100.) if name in ('LFR','AFR') else (1.,20.,100.)
        best=None
        for knots in configurations:
            f,trans,_=feature_design(z[tr],name,knots)
            fv,_,_=feature_design(z[va],name,knots,trans)
            gram=f.T@f;vg=fv.T@fv
            train_rhs=np.concatenate([f.T@moments[v][tr]@space(v).W for v in BASES],axis=1)
            val_rhs=np.concatenate([fv.T@moments[v][va]@space(v).W for v in BASES],axis=1)
            penalty=np.eye(len(gram))
            if name!='SPLINE':penalty[0,0]=0
            for strength in strengths:
                solution=cho_solve(cho_factor(gram+strength*penalty),train_rhs)
                a=0
                for v in BASES:
                    c=solution[:,a:a+v];rhs=val_rhs[:,a:a+v];a+=v
                    loss=(np.sum(c*(vg@c))-2*np.sum(c*rhs)+constant[va].sum())/len(va)
                    key=(loss,knots,v,strength)
                    if best is None or key<best:best=key
        value,knots,v,strength=best
        f,trans,keep=feature_design(z[full],name,knots)
        penalty=np.eye(f.shape[1])
        if name!='SPLINE':penalty[0,0]=0
        coef=cho_solve(cho_factor(f.T@f+strength*penalty),f.T@moments[v][full]@space(v).W)@space(v).W.T
        response='bspline';metadata=dict(knots=knots,basis=v,penalty=strength,validation_functional_loss=value)
    return dict(name=name,transformer=trans,keep=keep,knots=knots,
                coefficients=coef,response=response,v=v,metadata=metadata)

def predict_statistical(saved,z):
    features=feature_design(z,saved['name'],saved['knots'],saved['transformer'],saved['keep'])[0]
    return features@saved['coefficients']
