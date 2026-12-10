"""Development-only monotone power calibration, independent of semantic heads."""
import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path
import h5py
import numpy as np
import scipy
from scipy.optimize import minimize
from nyu_data import ROOT, DATA_PATH, SPLIT_PATH, load_nyu_splits
from nyu_metrics import EVAL_CROP, evaluate_nyu_depth
from inspect_unidepth_sample import read_json, sha256_file
from run_nyu_calibration import make_folds, read_strings
from run_nyu_scale_tradeoff import BASE, read_rows, read_pair, save_json, save_csv

KEYS = ('abs_rel', 'rmse_m', 'delta1')
METHODS = ('raw', 'global_B', 'sampled_scalar', 'power_global')
PIXELS = 4096
BOUNDS = ((np.log(.5), np.log(1.5)), (.5, 1.5))


def transform(pred, parameters):
    b, a = parameters
    return 3. * np.exp(b + a*np.log(np.asarray(pred, dtype=np.float64)/3.))


def objective(parameters, x, gt):
    b, a = parameters
    raw = 3.*np.exp(b+a*x)
    pred = np.clip(raw, .001, 10.)
    loss = float(np.mean(np.abs(pred-gt)/gt))
    slope = np.sign(pred-gt)*raw/gt*((raw > .001)&(raw < 10.))
    return loss, np.array([slope.mean(), (slope*x).mean()])


def fit(x, gt, initial, scalar=False):
    starts = [1.] if scalar else [1., .8, 1.2]
    records = []
    for a in starts:
        p0 = np.array([initial, a])
        if scalar:
            def fn(v):
                value, grad = objective([v[0], 1.], x, gt)
                return value, grad[:1]
            result = minimize(fn, p0[:1], jac=True, bounds=BOUNDS[:1], method='L-BFGS-B',
                              options={'maxiter': 150, 'ftol': 1e-12, 'gtol': 1e-8, 'maxls': 40})
            p = [float(result.x[0]), 1.]
        else:
            result = minimize(objective, p0, args=(x,gt), jac=True, bounds=BOUNDS,
                              method='L-BFGS-B', options={'maxiter':150,'ftol':1e-12,'gtol':1e-8,'maxls':40})
            p = result.x.tolist()
        records.append({'parameters': p, 'loss': objective(p,x,gt)[0],
                        'success': bool(result.success), 'message': str(result.message), 'iterations':int(result.nit)})
    best = min(records, key=lambda r:r['loss'])
    assert best['success'], records
    assert best['loss'] <= objective([initial,1.],x,gt)[0]+1e-10
    return best, records


def numerical_checks():
    rng = np.random.default_rng(407)
    x = rng.uniform(-8, 3, (8,512)); gt = rng.uniform(.01,9.9,x.shape)
    p = np.array([-.073,1.071]); _, grad = objective(p,x,gt)
    numeric=[]
    for j in range(2):
        # A larger step crosses an absolute-error kink in this fixture.
        step=np.zeros(2);step[j]=1e-7
        numeric.append((objective(p+step,x,gt)[0]-objective(p-step,x,gt)[0])/2e-7)
    assert np.allclose(grad,numeric,atol=1e-6,rtol=1e-6)
    depths=3*np.exp(x)
    assert np.allclose(transform(depths,[-.06,1.]),np.exp(-.06)*depths,atol=1e-12)
    trainx=rng.uniform(-1,1,(12,128)); truth=3*np.exp(-.08+1.12*trainx)
    recovered,_=fit(trainx,truth,-.06)
    assert np.max(np.abs(np.array(recovered['parameters'])-[-.08,1.12]))<1e-5
    return {'clipped_absrel_gradient_finite_difference':True,'a_one_recovers_global_scale':True,
            'synthetic_known_power_recovered':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output-dir',default='outputs/nyu/unidepth_v2_vits14/power_global_independent_20261115_cv')
    args=parser.parse_args();out=ROOT/args.output_dir
    if not args.execute:print(f'Use --execute to create {out}');return
    out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    sources=[Path(__file__),SPLIT_PATH,BASE/'development_baseline/per_image_metrics.csv',
             BASE/'scale_tradeoff/folds.json',BASE/'calibration_cv/per_image_metrics.csv',
             *[ROOT/'scripts'/f for f in ('nyu_data.py','nyu_metrics.py','run_nyu_scale_tradeoff.py','run_nyu_calibration.py','inspect_unidepth_sample.py')]]
    hashes={str(p.relative_to(ROOT)):sha256_file(p) for p in sources}
    save_json(out/'protocol.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
        'classification':'Custom lightweight monotone depth calibration; NOT strict single-scale Direction B',
        'formula':'3 meters * exp(b) * (P / 3 meters)^a; then course clipping',
        'trainable_parameters':2,'parameter_bounds':BOUNDS,'methods':METHODS,
        'fit':'Image-equal clipped AbsRel, fixed 4096 uniformly sampled valid pixels per image; deterministic seed 20261115+image_index; no replacement',
        'selection':'Fixed family and bounds; three training-only starts, select lowest training loss; no hyperparameter search or outer-validation selection',
        'acceptance':'All three pooled OOF metrics improve over B by >1e-6; substantial target >=5% relative AbsRel reduction, main target >=10%; no automatic test evaluation',
        'scope':'Official 795 development images only, historical scene-disjoint five folds, no semantic head or flip cache inputs',
        'source_sha256':hashes,'numpy':np.__version__,'scipy':scipy.__version__})
    checks=numerical_checks();print('Numerical checks passed',flush=True)
    rows=read_rows('development');ids=[int(r['python_index']) for r in rows]
    assert ids==load_nyu_splits()['development'].tolist()
    x=[];g=[];sample_positions=[]
    with h5py.File(DATA_PATH,'r') as data:
        scenes=read_strings(data,'scenes');folds=make_folds(ids,scenes)
        oldfolds=read_json(BASE/'scale_tradeoff/folds.json')
        for n,(idx,row) in enumerate(zip(ids,rows)):
            pred,gt=read_pair(data,'development',row)
            pc=pred[EVAL_CROP].astype(np.float64).ravel();gc=gt[EVAL_CROP].astype(np.float64).ravel()
            valid=np.flatnonzero(np.isfinite(gc)&(gc>.001)&(gc<10))
            chosen=np.random.default_rng(20261115+idx).choice(valid,size=PIXELS,replace=False)
            sample_positions.append(chosen);x.append(np.log(pc[chosen]/3));g.append(gc[chosen])
            if (n+1)%200==0:print(f'Development data verified {n+1}/795',flush=True)
    x=np.array(x);g=np.array(g)
    np.savez_compressed(out/'training_samples.npz',indices=ids,crop_flat_positions=sample_positions,log_prediction_over_3=x,gt=g)
    mapping={idx:n for n,idx in enumerate(ids)};assignment={}
    for f,old in zip(folds,oldfolds):
        assert f['fit_indices']==old['fit_indices'] and f['validation_indices']==old['validation_indices']
        pos=[mapping[i] for i in f['fit_indices']];s=old['scales']['absrel_unclipped']
        one,one_runs=fit(x[pos],g[pos],np.log(s),scalar=True)
        power,power_runs=fit(x[pos],g[pos],one['parameters'][0])
        f.update({'global_B_scale':s,'scalar_fit':one,'power_fit':power,'scalar_runs':one_runs,'power_runs':power_runs})
        for idx in f['validation_indices']:assignment[idx]=(f['fold'],s,one['parameters'],power['parameters'])
        print(f"Fold {f['fold']+1}: power parameters={power['parameters']}",flush=True)
    save_json(out/'folds.json',folds)
    with (BASE/'calibration_cv/per_image_metrics.csv').open() as stream:
        historical={(int(r['python_index']),r['method']):r for r in csv.DictReader(stream)}
    records=[];sample_full_errors=[];timings=[]
    with h5py.File(DATA_PATH,'r') as data:
        for n,(idx,row) in enumerate(zip(ids,rows)):
            pred,gt=read_pair(data,'development',row);fold,s,one,power=assignment[idx]
            for method,param in zip(METHODS,([0.,1.],[np.log(s),1.],one,power)):
                begin=time.perf_counter();adjusted=transform(pred,param);elapsed=time.perf_counter()-begin
                if method=='power_global':timings.append(elapsed*1000)
                metric=evaluate_nyu_depth(adjusted,gt)
                if method in ('raw','global_B'):
                    old=historical[(idx,'baseline' if method=='raw' else 'absrel_unclipped')]
                    assert all(abs(metric[k]-float(old[k]))<1e-12 for k in KEYS)
                records.append({'python_index':idx,'scene':scenes[idx],'fold':fold,'method':method,
                                'log_scale_at_3m':param[0],'exponent':param[1],**metric})
                if method=='power_global':sample_full_errors.append(objective(param,x[n],g[n])[0]-metric['abs_rel'])
            if (n+1)%200==0:print(f'Full-resolution OOF scoring {n+1}/795',flush=True)
    save_csv(out/'per_image_metrics.csv',records)
    means={m:{k:float(np.mean([r[k] for r in records if r['method']==m])) for k in KEYS} for m in METHODS}
    per_fold=[{'fold':f['fold'],'methods':{m:{k:float(np.mean([r[k] for r in records if r['method']==m and r['fold']==f['fold']])) for k in KEYS} for m in METHODS}} for f in folds]
    matrices={m:np.array([[r[k] for k in KEYS] for r in records if r['method']==m]) for m in METHODS}
    diff=matrices['power_global']-matrices['global_B'];groups=sorted({scenes[i] for i in ids})
    sums=np.array([diff[[scenes[i]==s for i in ids]].sum(axis=0) for s in groups]);counts=np.array([sum(scenes[i]==s for i in ids) for s in groups])
    sample=np.random.default_rng(20261115).integers(0,len(groups),(10000,len(groups)))
    boot=sums[sample].sum(axis=1)/counts[sample].sum(axis=1)[:,None]
    delta=diff.mean(axis=0);gain=1-means['power_global']['abs_rel']/means['global_B']['abs_rel']
    summary={'methods':means,'per_fold':per_fold,'candidate_minus_B':dict(zip(KEYS,delta.tolist())),
             'absrel_relative_reduction_vs_B':gain,'all_three_improve':bool(delta[0]<-1e-6 and delta[1]<-1e-6 and delta[2]>1e-6),
             'five_percent_absrel_target_met':bool(gain>=.05),'ten_percent_absrel_target_met':bool(gain>=.1),
             'paired_scene_bootstrap_95pct':{k:np.quantile(boot[:,j],[.025,.975]).tolist() for j,k in enumerate(KEYS)},
             'absrel_improved_worsened_tied_vs_B':[int((diff[:,0]<-1e-6).sum()),int((diff[:,0]>1e-6).sum()),int((abs(diff[:,0])<=1e-6).sum())],
             'full_resolution_metrics':True,'validation_sample_minus_full_absrel_mean':float(np.mean(sample_full_errors)),
             'median_transform_ms':float(np.median(timings)),'timing_scope':'CPU float64 full-map power transform only; no model inference, IO, clipping or scoring',
             'test_evaluated':False,'full_development_model_fitted':False,'wall_seconds':time.perf_counter()-started}
    save_json(out/'summary.json',summary)
    assert len(records)==len({(r['python_index'],r['method']) for r in records})==3180
    assert all(sha256_file(ROOT/p)==h for p,h in hashes.items())
    save_json(out/'verification.json',{**checks,'historical_raw_B_metrics_reproduced':True,
              'folds_match_historical_and_scene_disjoint':True,'unique_rows':3180,'source_hashes_unchanged':True,'test_data_read':False})
    save_json(out/'completion.json',{'status':'complete','artifacts_sha256':{p.name:sha256_file(p) for p in out.iterdir() if p.is_file()}})
    print(str(summary),flush=True)


if __name__=='__main__':main()
