"""Development identities, partition definitions, and atomic outputs."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLAN = ROOT/'direction_bc_planning'
NYU = ROOT/'outputs/nyu/unidepth_v2_vits14'
RAW = NYU/'development_baseline'
HIST = ROOT/'direction_c_optimization/run'
FEATURES = NYU/'spatial_residual_independent_20261115/development_features'

def obj(p):
    return json.loads(p.read_text(encoding='utf8'))

def rows(p):
    with p.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()

def write_json(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(p)

def write_csv(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(p)

FOLDS=obj(ROOT/'reports/nyu_ablation/scale_fits/outer_folds.json')
ARCH={int(r['python_index']):r for r in rows(RAW/'per_image_metrics.csv')}
IDS=sorted(ARCH)
HOLD={i for e in obj(PLAN/'manual_panel.json')['entries'] for i in e['image_order']}
FOLD={i:f['fold'] for f in FOLDS for i in f['validation_indices']}
SCENE={int(r['index']):r['scene'] for r in rows(PLAN/'development_check.csv')}
def split(tag):
    if tag=='panel':
        fit,val=sorted(set(IDS)-HOLD),sorted(HOLD)
    elif tag=='inner':
        fit=[i for i in IDS if i not in HOLD and FOLD[i]!=0]
        val=[i for i in IDS if i not in HOLD and FOLD[i]==0]
    else:
        rec=FOLDS[int(tag)]
        fit,val=rec['fit_indices'],rec['validation_indices']
    assert not {SCENE[i] for i in fit}&{SCENE[i] for i in val}
    return fit,val

def raw_path(i):
    return RAW/ARCH[i]['prediction_file']

def field_file(tag):
    return HERE/'spatial'/f'{tag}.npz'

def depth_from_grid(raw,grid,scale):
    import torch
    from run_nyu_spatial_residual_independent import upsample
    with torch.inference_mode():
        field=upsample(torch.as_tensor(grid,device='cuda')[None])[0].double()
        return (torch.as_tensor(raw,device='cuda').double()*scale*(.75*field).exp()).cpu().numpy()

def check_inputs():
    from nyu_data import load_nyu_splits
    assert IDS==sorted(map(int,load_nyu_splits()['development']))
    assert set(IDS)==set(FOLD)==set(SCENE) and len(HOLD)==112
    assert len({SCENE[i] for i in HOLD})==30
    assert all((SCENE[i] in {SCENE[j] for j in HOLD})==(i in HOLD) for i in IDS)
    record=obj(PLAN/'development_check.json')
    assert digest(PLAN/'development_check.csv')==record['per_image_sha256']
    assert digest(PLAN/'check_global_scale.py')==record['source_sha256']
    for f,g in zip(FOLDS,obj(ROOT/'outputs/nyu/strict_5_3b_rerun/fold_indices.json')):
        assert f['fit_indices']==g['fit_indices'] and f['validation_indices']==g['validation_indices']
    for r in obj(ROOT/'instruction&requirement/versions.json')['versions']:
        if r['id']=='v3': assert digest(ROOT/'instruction&requirement'/r['filename'])==r['sha256']
    write_json(HERE/'partitions.json',{tag:dict(zip(('fit','validation'),split(tag))) for tag in ['inner','panel',*map(str,range(5))]})

