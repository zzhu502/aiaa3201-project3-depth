"""Two-parameter RGB-predicted-focal scale head; development only."""
import argparse
import csv
import time
from pathlib import Path
from datetime import datetime, timezone
import h5py
import numpy as np
from scipy.optimize import minimize
from extract_nyu_encoder_features import load_frozen_model
from nyu_data import ROOT, DATA_PATH, load_nyu_splits
from nyu_metrics import evaluate_nyu_depth
from inspect_unidepth_sample import sha256_file, read_json
from run_nyu_calibration import make_folds, read_strings
from run_nyu_scale_tradeoff import BASE, read_rows, read_pair, save_json, save_csv

KEYS=('abs_rel','rmse_m','delta1')


def objective(v, p, gt, feature):
    raw=p*np.exp(v[0]+v[1]*feature[:,None]);d=np.clip(raw,.001,10.)
    slope=np.sign(d-gt)*raw/gt*((raw>.001)&(raw<10))
    return float(np.mean(abs(d-gt)/gt)),np.array([slope.mean(),(slope*feature[:,None]).mean()])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--execute',action='store_true')
    args=ap.parse_args();out=BASE/'camera_scale_independent_20261115'
    if not args.execute:print(out);return
    out.mkdir(exist_ok=False);start=time.perf_counter()
    cache=BASE/'power_global_independent_20261115_cv'
    sources=[Path(__file__),cache/'training_samples.npz',cache/'folds.json',
        BASE/'development_baseline/run_info.json',BASE/'development_baseline/per_image_metrics.csv',
        *[ROOT/'scripts'/f for f in ('extract_nyu_encoder_features.py','nyu_metrics.py','nyu_data.py','nyu_runtime.py','run_nyu_calibration.py','run_nyu_scale_tradeoff.py')]]
    hashes={str(p.relative_to(ROOT)):sha256_file(p) for p in sources}
    save_json(out/'protocol.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
        'classification':'Custom image-dependent calibration, not strict B',
        'formula':'s_i=exp(b+alpha*(log(sqrt((fx_pred/640)*(fy_pred/480)))-training_mean_log_focal)); clip(s_i*P)',
        'inputs':'RGB-only predicted intrinsics from frozen original model; no GT camera or GT-derived inference features',
        'fit':'Two coefficients, image-equal sampled clipped AbsRel; bounds b=[log(.5),log(1.5)], alpha=[-2,2]; starts alpha=-1,0,1; choose lowest training loss',
        'evaluation':'Same five scene folds, 795 images, full pixels; no test data; mean three-metric acceptance and 5%/10% AbsRel goals',
        'source_sha256':hashes})
    with np.load(cache/'training_samples.npz') as z:
        ids=z['indices'].tolist();p=3*np.exp(z['log_prediction_over_3']);gt_sample=z['gt']
    assert ids==load_nyu_splits()['development'].tolist()
    rows=read_rows('development');baseline=read_json(BASE/'development_baseline/run_info.json')
    model=load_frozen_model(baseline)
    import torch
    features=[];intrinsics=[]
    observed=[]
    def hook(module,inputs):
        t=inputs[0];observed.append({'shape':list(t.shape),'dtype':str(t.dtype),
            'cuda_autocast_enabled':bool(torch.is_autocast_enabled()),'cuda_autocast_dtype':str(torch.get_autocast_dtype('cuda'))})
    handle=model.pixel_encoder.register_forward_pre_hook(hook)
    with h5py.File(DATA_PATH,'r') as data:
        scenes=read_strings(data,'scenes');folds=make_folds(ids,scenes)
        for n,(idx,row) in enumerate(zip(ids,rows)):
            rgb=np.ascontiguousarray(data['images'][idx].transpose(2,1,0))
            observed.clear()
            with torch.inference_mode():
                result=model.infer(torch.from_numpy(rgb).permute(2,0,1).contiguous())
            assert observed==[baseline['network_input']]
            raw,_=read_pair(data,'development',row)
            assert np.array_equal(result['depth'][0,0].float().cpu().numpy(),raw)
            k=result['intrinsics'][0].float().cpu().numpy().astype(np.float64)
            assert np.isfinite(k).all() and k[0,0]>0 and k[1,1]>0
            intrinsics.append(k);features.append(.5*(np.log(k[0,0]/640)+np.log(k[1,1]/480)))
            if (n+1)%200==0:print(f'RGB-only camera feature {n+1}/795',flush=True)
    handle.remove();del model;torch.cuda.empty_cache();features=np.array(features)
    np.savez_compressed(out/'camera_features.npz',indices=ids,intrinsics=intrinsics,log_normalized_focal=features)
    # Independent gradient check includes clipped predictions.
    xx=np.linspace(-1,1,16);pp=np.linspace(.0001,20,16*32).reshape(16,32);gg=np.full_like(pp,2.7)
    v=np.array([-.08,.31]);_,grad=objective(v,pp,gg,xx)
    numeric=[(objective(v+np.eye(2)[j]*1e-7,pp,gg,xx)[0]-objective(v-np.eye(2)[j]*1e-7,pp,gg,xx)[0])/2e-7 for j in range(2)]
    assert np.allclose(grad,numeric,atol=1e-6,rtol=1e-6)
    previous=read_json(cache/'folds.json');pos={idx:n for n,idx in enumerate(ids)};assignments={}
    for f,old in zip(folds,previous):
        assert f['fit_indices']==old['fit_indices'] and f['validation_indices']==old['validation_indices']
        fit=[pos[i] for i in f['fit_indices']];center=float(features[fit].mean());runs=[]
        for a in [-1.,0.,1.]:
            opt=minimize(objective,[np.log(old['global_B_scale']),a],args=(p[fit],gt_sample[fit],features[fit]-center),
                jac=True,method='L-BFGS-B',bounds=[(np.log(.5),np.log(1.5)),(-2.,2.)],
                options={'maxiter':150,'ftol':1e-12,'gtol':1e-8,'maxls':40})
            runs.append({'parameters':opt.x.tolist(),'loss':float(opt.fun),'success':bool(opt.success),'message':str(opt.message)})
        best=min(runs,key=lambda r:r['loss']);assert best['success']
        assert best['loss']<=objective([np.log(old['global_B_scale']),0],p[fit],gt_sample[fit],features[fit]-center)[0]+1e-10
        f.update({'center':center,'fit':best,'runs':runs,'global_B_scale':old['global_B_scale']})
        b,a=best['parameters']
        for idx in f['validation_indices']:assignments[idx]=(f['fold'],old['global_B_scale'],float(np.exp(b+a*(features[pos[idx]]-center))))
        print(f"Fold {f['fold']+1}: {best['parameters']}",flush=True)
    save_json(out/'folds.json',folds)
    with (BASE/'calibration_cv/per_image_metrics.csv').open() as stream:
        hist={(int(r['python_index']),r['method']):r for r in csv.DictReader(stream)}
    records=[]
    with h5py.File(DATA_PATH,'r') as data:
        for idx,row in zip(ids,rows):
            raw,gt=read_pair(data,'development',row);fold,sb,sc=assignments[idx]
            for method,s in [('global_B',sb),('camera_scale',sc)]:
                m=evaluate_nyu_depth(raw.astype(np.float64)*s,gt)
                if method=='global_B':assert all(abs(m[k]-float(hist[idx,'absrel_unclipped'][k]))<1e-12 for k in KEYS)
                records.append({'python_index':idx,'scene':scenes[idx],'fold':fold,'method':method,'scale':s,**m})
    save_csv(out/'per_image_metrics.csv',records)
    means={m:{k:float(np.mean([r[k] for r in records if r['method']==m])) for k in KEYS} for m in ['global_B','camera_scale']}
    arrays={m:np.array([[r[k] for k in KEYS] for r in records if r['method']==m]) for m in means}
    diff=arrays['camera_scale']-arrays['global_B'];groups=sorted({scenes[i] for i in ids})
    sums=np.array([diff[[scenes[i]==s for i in ids]].sum(axis=0) for s in groups]);counts=np.array([sum(scenes[i]==s for i in ids) for s in groups])
    samples=np.random.default_rng(20261115).integers(0,len(groups),(10000,len(groups)))
    boot=sums[samples].sum(axis=1)/counts[samples].sum(axis=1)[:,None];d=diff.mean(axis=0)
    gain=1-means['camera_scale']['abs_rel']/means['global_B']['abs_rel']
    summary={'methods':means,'candidate_minus_B':dict(zip(KEYS,d.tolist())),'absrel_relative_reduction':gain,
        'all_three_improve':bool(d[0]<-1e-6 and d[1]<-1e-6 and d[2]>1e-6),'five_percent_target':bool(gain>=.05),'ten_percent_target':bool(gain>=.1),
        'bootstrap_95pct':{k:np.quantile(boot[:,j],[.025,.975]).tolist() for j,k in enumerate(KEYS)},
        'per_fold':[{'fold':f['fold'],'methods':{m:{k:float(np.mean([r[k] for r in records if r['method']==m and r['fold']==f['fold']])) for k in KEYS} for m in means}} for f in folds],
        'test_evaluated':False,'full_development_model_fitted':False,'wall_seconds':time.perf_counter()-start}
    save_json(out/'summary.json',summary)
    assert len(records)==len({(r['method'],r['python_index']) for r in records})==1590
    assert all(sha256_file(ROOT/p)==h for p,h in hashes.items())
    save_json(out/'verification.json',{'gradient_check':True,'baseline_predictions_exact_795':True,'historical_B_reproduced':True,'scene_isolation':True,'source_hashes_unchanged':True,'test_data_read':False})
    save_json(out/'completion.json',{'status':'complete','artifacts_sha256':{p.name:sha256_file(p) for p in out.iterdir() if p.is_file()}})
    print(summary,flush=True)


if __name__=='__main__':main()
