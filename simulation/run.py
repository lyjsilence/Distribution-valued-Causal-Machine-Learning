from pathlib import Path
import numpy as np
import joblib
import torch
from .data import sample,outcome,folds,DOSES,CONTRASTS,quadrature,density
from .functional import fit_statistical,predict_statistical,space
from .gps import fit_gps
from .training import fit_nfr,load_nfr,nfr_coefficients,fit_cnf,load_cnf,cnf_density,fit_features
from .oracle import conditional_reference
from .estimation import weights,functional_scores,fit_cdf,cdf_contribution,population_scores


def pooled_loss(estimate,truth,w):
    error=np.stack([(estimate[...,a,:]-estimate[...,b,:])-(truth[a]-truth[b]) for a,b in CONTRASTS],axis=-2)
    return (error**2@w).mean(-1)


def nuisance(rep,fold,z,y,split,directory,device,original=True):
    directory.mkdir(parents=True,exist_ok=True)
    nfrfile=directory/f'nfr_r{rep:03d}_f{fold}.pt'
    if not nfrfile.exists():torch.save(fit_nfr(z,y,split,17003+fold+1009*rep,device),nfrfile)
    nfr=torch.load(nfrfile,map_location='cpu');model=load_nfr(nfr,device)
    cnffile=directory.parent/'gps'/f'cnf_r{rep:03d}_f{fold}.pt'
    cnffile.parent.mkdir(exist_ok=True)
    if not cnffile.exists():torch.save(fit_cnf(z,split,17003+fold+1009*rep,device),cnffile)
    cnf=torch.load(cnffile,map_location='cpu');cnfmodel=load_cnf(cnf,device)
    statistical=[]
    if original:
        for name in ('LFR','AFR','SPLINE','GCV'):
            file=directory/f'{name}_r{rep:03d}_f{fold}.joblib'
            if not file.exists():joblib.dump(fit_statistical(name,z,y,split),file)
            statistical.append(joblib.load(file))
    return nfr,model,cnf,cnfmodel,statistical


def fit_original(rep,z,y,cache,device):
    q,w=quadrature();n=len(z);m=y.shape[1];index=np.searchsorted(np.arange(1,m+1)/m,q,side='left').clip(0,m-1)
    dr=np.zeros((5,3,len(q)));ipw=np.zeros_like(dr);dml=np.zeros((5,5,3,len(q)))
    truth=np.zeros((3,len(q)));loss=np.zeros(5);gps_loss=np.zeros(5)
    terms=[];empirical=np.zeros((3,m));cdf=np.zeros((3,1401))
    for fold,(split,heldout) in enumerate(folds(rep,n)):
        nfr,model,cnf,cnfmodel,statistical=nuisance(rep,fold,z,y,split,cache/'original',device)
        evals=[]
        for a in DOSES:
            raw=z[heldout].copy();raw[:,-1]=a;evals.append(raw)
        file=cache/'gps'/f'density_r{rep:03d}_f{fold}.npz'
        if file.exists():
            with np.load(file) as f:gps=f['density']
        else:
            gps=np.concatenate((fit_gps(z,split,evals),np.array([cnf_density(cnf,cnfmodel,raw,device) for raw in evals])[None]))
            np.savez_compressed(file,density=gps)
        ww=np.array([weights(z,split[2],heldout,p) for p in gps])
        exact=np.array([density(z[heldout,:10],np.full(len(heldout),a)) for a in DOSES])
        gps_loss+=np.sum((gps-exact)**2,axis=(1,2))/(3*n)
        coefficients=np.zeros((3,nfr['v']))
        for start in range(0,len(heldout),64):
            rows=heldout[start:start+64]
            ref=conditional_reference(z[rows,:10],z[:,-1].mean(),q,device=device)
            truth+=ref.sum(1)/n
            for ai,a in enumerate(DOSES):
                raw=z[rows].copy();raw[:,-1]=a
                coeff=nfr_coefficients(nfr,model,raw,device)
                mu=[]
                for saved in statistical:
                    value=predict_statistical(saved,raw)
                    mu.append(value[:,index] if saved['response']=='step' else value@space(saved['v'],m).evaluate(q).T)
                mu=np.array(mu+[coeff@space(nfr['v'],m).evaluate(q).T])
                loss+=np.sum((mu-ref[ai])**2@w,axis=1)/(3*n)
                local=ww[:,ai,start:start+len(rows)]
                observed=y[rows][:,index]
                dr[:,ai]+=mu.sum(1)/n
                ipw[:,ai]+=local@observed/n
                dml[:,:,ai]+=mu.sum(1)[:,None,:]/n+np.einsum('gn,onq->ogq',local,observed[None]-mu)/n
                coefficients[ai]+=(coeff*(1-local[4,:,None])).sum(0)/n
        terms.append((nfr['v'],coefficients));empirical+=ww[4]@y[heldout]/n
        file=cache/'original'/f'cdf_r{rep:03d}_f{fold}.npz'
        if file.exists():
            with np.load(file) as f:cdf+=f['contribution']
        else:
            featurefile=cache/'original'/f'features_r{rep:03d}_f{fold}.pt'
            if not featurefile.exists():torch.save(fit_features(z,y,split,17003+fold+1009*rep,device),featurefile)
            feature_model=torch.load(featurefile,map_location='cpu')
            saved=fit_cdf(z,y,split[2],feature_model)
            contribution=cdf_contribution(saved,feature_model,z,y,heldout,ww[4])
            np.savez_compressed(file,contribution=contribution);cdf+=contribution
    framework=np.stack([np.stack((dr[o],ipw[g],dml[o,g])) for o,g in ((4,4),(4,0),(0,4),(0,0))])
    scores=np.stack((functional_scores(terms,empirical),population_scores(cdf,np.linspace(-6,8,1401))),axis=1)
    return dict(outcome_loss=loss,gps_loss=np.sqrt(gps_loss),crossed_loss=pooled_loss(dml,truth,w),
                framework_loss=pooled_loss(framework,truth,w),figure=framework[0,:,2]-framework[0,:,0],
                figure_truth=truth[2]-truth[0],policy_estimates=scores)


def fit_grid(rep,z,y,case,cache,reference,device):
    q=reference['quantiles'];estimate=np.zeros((3,len(q)));n=len(z);index=np.searchsorted(np.arange(1,101)/100,q,side='left').clip(0,99)
    for fold,(split,heldout) in enumerate(folds(rep,n)):
        nfr,model,cnf,cnfmodel,_=nuisance(rep,fold,z,y,split,cache/case,device,False)
        gps=np.load(cache/'gps'/f'density_r{rep:03d}_f{fold}.npz')['density'][4]
        ww=weights(z,split[2],heldout,gps)
        for ai,a in enumerate(DOSES):
            raw=z[heldout].copy();raw[:,-1]=a
            coeff=nfr_coefficients(nfr,model,raw,device)
            local=(coeff*(1-ww[ai,:,None])).sum(0)/n
            estimate[ai]+=local@space(nfr['v']).evaluate(q).T+(ww[ai]@y[heldout]/n)[index]
    return estimate


def train(reference,grid_reference,cache,reps=100,device='cuda'):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    cases=('dispersion','upper_tail','lower_tail')
    results=[]
    for rep in range(reps):
        file=cache/f'r{rep:03d}.npz'
        if file.exists():
            with np.load(file) as f:results.append({k:f[k] for k in f.files})
            continue
        z,u,base,noise=sample(rep)
        result=fit_original(rep,z,outcome(z,u,base,noise),cache,device)
        gridloss=reference['grid_loss'][rep].copy()
        for ci,case in enumerate(cases):
            estimate=fit_grid(rep,z,outcome(z,u,base,noise,case),case,cache,grid_reference,device)
            gridloss[ci,3]=pooled_loss(estimate,grid_reference['truth'][rep,ci],grid_reference['weights'])
        result['grid_loss']=gridloss
        np.savez_compressed(file,**result);results.append(result)
        print('Replication',rep+1,'of',reps,flush=True)
    output={k:np.stack([r[k] for r in results]) for k in results[0]}
    for key in ('quantiles','weights','parameters'):output[key]=reference[key]
    output['policy_truth']=reference['policy_truth'][:reps]
    return output
