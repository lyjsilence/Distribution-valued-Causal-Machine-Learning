from pathlib import Path
import numpy as np
import torch
from .data import inputs,folds,DOSES,GRIDS,CONTRASTS
from .training import load_nfr,nfr_coefficients,load_cnf,cnf_density
from .estimation import functional_scores,population_scores
from .oracle import reconstruct


def check(cache,device='cpu'):
    cache=Path(cache);torch.set_num_threads(1)
    reference=Path(__file__).resolve().parents[1]/'reference'
    with np.load(reference/'results.npz') as f:
        expected=f['policy_estimates'];grid_loss=f['grid_loss']
    with np.load(reference/'grid_truth.npz') as f:truth={k:f[k] for k in f.files}
    replications=sorted(int(p.stem[1:]) for p in cache.glob('r*.npz'))
    if not replications:raise FileNotFoundError('No saved replications in '+str(cache))
    for rep in sorted(set((replications[0],replications[-1]))):
        z=inputs(rep)
        for fold,(_,heldout) in enumerate(folds(rep)):
            rows=z[heldout[:32]]
            for case in ('original','dispersion','upper_tail','lower_tail'):
                saved=torch.load(cache/case/f'nfr_r{rep:03d}_f{fold}.pt',map_location='cpu')
                model=load_nfr(saved,device)
                for a in DOSES:
                    raw=rows.copy();raw[:,-1]=a;coef=nfr_coefficients(saved,model,raw,device)
                    assert np.isfinite(coef).all() and np.min(np.diff(coef,axis=1))>=-1e-8
            saved=torch.load(cache/'gps'/f'cnf_r{rep:03d}_f{fold}.pt',map_location='cpu')
            model=load_cnf(saved,device)
            assert np.isfinite(cnf_density(saved,model,rows,device)).all()
            with np.load(cache/'gps'/f'density_r{rep:03d}_f{fold}.npz') as f:density=f['density'][4,:,:32]
            for ai,a in enumerate(DOSES):
                raw=rows.copy();raw[:,-1]=a
                np.testing.assert_allclose(cnf_density(saved,model,raw,device),density[ai],rtol=0,atol=3e-5)
        file=cache/'original'/f'function_r{rep:03d}.npz'
        if file.exists():
            with np.load(file) as f:
                coefficients=[(int(v),f[f'coeff{fold}']) for fold,v in enumerate(f['bases'])]
                actual=functional_scores(coefficients,f['empirical_step'])
            np.testing.assert_allclose(actual,expected[rep,:,0],rtol=0,atol=2e-10)
            cdf=sum(np.load(cache/'original'/f'cdf_r{rep:03d}_f{fold}.npz')['contribution'] for fold in (0,1))
            np.testing.assert_allclose(population_scores(cdf,np.linspace(-6,8,1401)),expected[rep,:,1],rtol=0,atol=2e-10)
        for ci in range(3):
            estimates=truth['estimates'][rep,ci];actual=truth['truth'][rep,ci]
            error=np.array([(estimates[a]-estimates[b])-(actual[a]-actual[b]) for a,b in CONTRASTS])
            np.testing.assert_allclose(np.mean(error**2@truth['weights']),grid_loss[rep,ci,3],rtol=0,atol=2e-10)
            for gi,knots in enumerate(GRIDS):
                curve=reconstruct(truth['points'][rep,ci,gi],knots,truth['means'][rep,ci],knots)
                np.testing.assert_allclose(curve,truth['points'][rep,ci,gi],rtol=0,atol=2e-12)
        print('Checked saved models and functionals for replication',rep)
