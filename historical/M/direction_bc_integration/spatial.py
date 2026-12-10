"""Replay primary M exactly, then refit the same recipe for isolated discovery/panel."""
import sys
import h5py
import torch
from study_io import *
import run_nyu_spatial_residual_independent as s
from run_nyu_camera_depth_independent import SampledAbsRel, camera_head
from nyu_calibration import prepare_fit_data, fit_scale

def main(tags):
    check_inputs()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data=s.Development(FEATURES)
    with np.load(s.checked_file(s.PRIOR_RUN,'features.npz')) as v:
        assert np.array_equal(v['indices'],data.indices)
        focal=v['focal']
    scored={(int(r['python_index']),int(r['fold'])):r for r in rows(ROOT/'reports/nyu_ablation/development/per_image_metrics.csv') if r['method']=='camera_mlp_075'}
    for tag in tags:
        fit,held=split(tag)
        fidx=data.positions(fit)
        if tag.isdigit():
            rec=FOLDS[int(tag)]
            camera=rec['camera_reference']
            scalar=rec['global_B_fit']['scale']
            seed=s.SEED+100*int(tag)+23
        else:
            stats=[prepare_fit_data(data.prediction[data.location[i]].cpu().numpy(),data.truth[data.location[i]].cpu().numpy()) for i in fit]
            scalar=fit_scale(stats,'absrel_unclipped')['scale']
            del stats
            with np.load(s.checked_file(s.SAMPLING_RUN,'training_samples.npz')) as v:
                loss=SampledAbsRel(3*np.exp(v['log_prediction_over_3']),v['gt'])
            _,_,camera=camera_head(loss,focal,fidx.cpu().numpy(),scalar)
            del loss
            seed=s.SEED+23
        scales=s.scales_for_camera(focal,camera)
        head,history=s.train_head(data,fidx,scales,'mlp_field',seed)
        out=field_file(tag)
        out.parent.mkdir(exist_ok=True)
        grids=[]
        errors=[]
        with torch.inference_mode():
            for batch in data.positions(held).split(s.BATCH):
                grid=head(data.features[batch],data.pooled[batch])
                grids.extend(grid.cpu().numpy())
                if tag.isdigit():
                    pred=data.prediction[batch].double()*scales[batch,None,None]*(.75*s.upsample(grid).double()).exp()
                    actual=s.score_batch(pred,data.truth[batch])
                    old=[[float(scored[int(data.indices[j]),int(tag)][k]) for k in s.METRICS] for j in batch.tolist()]
                    errors.extend(np.abs(actual-old))
        np.savez(out,indices=held,grid=np.stack(grids),scale=scales[data.positions(held)].cpu().numpy())
        weights=out.with_suffix('.pt')
        torch.save(head.state_dict(),weights)
        diff=np.max(errors,axis=0).tolist() if errors else None
        write_json(out.with_suffix('.json'),dict(fit=fit,held=held,seed=seed,scalar=scalar,camera=camera,history=history,field_sha=digest(out),weight_sha=digest(weights),max_abs_archive_score_difference=diff))
        print(tag,'trained',len(fit),'held',len(held),'max per-image archive differences',diff,flush=True)
        if errors: assert np.max(diff)<1e-11
if __name__=='__main__':
    main(sys.argv[1:])

