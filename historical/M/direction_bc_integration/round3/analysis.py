"""Image-equal estimates with a paired scene bootstrap and an inference-feature probe."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
DEST=Path(__file__).resolve().parent
sys.path.insert(0,str(DEST.parent))
from study_io import rows,obj,write_json,write_csv,FOLD,SCENE,IDS,HOLD,digest

def ci(indices,values):
    v=np.array(values,float);ok=np.isfinite(v);v=v[ok]
    if not len(v):return dict(images=0,scenes=0,mean=None,ci95=None)
    ids=np.array(indices)[ok]
    ss,j=np.unique([SCENE[i] for i in ids],return_inverse=True)
    n=len(ss);draw=np.random.default_rng(1511).multinomial(n,np.full(n,1/n),3000)
    den=draw@np.bincount(j);num=draw@np.bincount(j,weights=v)
    return dict(images=len(ids),scenes=n,mean=float(np.mean(v)),ci95=np.quantile(num[den>0]/den[den>0],[.025,.975]).tolist())

def src(g,domain='restricted'):
    return DEST/'samples'/(domain+'_'+''.join(map(str,sorted(g))))

def capabilities():
    table=[r for k in range(5) for r in rows(src([k])/'per_image.csv')]
    ids=[int(r['index']) for r in table]
    assert sorted(ids)==[i for i in IDS if i not in HOLD]
    write_csv(DEST/'capability/per_image.csv',table)
    result={}
    for key in table[0]:
        if key.endswith('_num'):
            label=key[:-4];n=np.array([int(r[key]) for r in table]);d=np.array([int(r[label+'_den']) for r in table])
            result[label]=dict(**ci(ids,np.divide(n,d,out=np.full(len(n),np.nan),where=d!=0)),numerator=int(n.sum()),denominator=int(d.sum()))
        if key.endswith('_w'):
            result[key]=ci(ids,[float(r[key]) if r[key] else np.nan for r in table])
            count=key[:-2]+'_n'
            if count in table[0]:result[key]['sites']=sum(int(r[count]) for r in table)
    for a,b in [('new_contour_w','texture_false_w'),('lost_step_w','new_step_w'),('positive_w','negative_w'),('restore_lost','retain_contour')]:
        def val(row,k):
            if k in row:return float(row[k]) if row[k] else np.nan
            n=int(row[k+'_den'])
            return float(row[k+'_num'])/n if n else np.nan
        result[a+'-minus-'+b]=ci(ids,[val(r,a)-val(r,b) for r in table])
    write_json(DEST/'capability/summary.json',result)
    print({k:result[k] for k in ['wrong_choice','unavailable_among_misses','weak_supported','retain_contour','restore_lost']},flush=True)

def examples(p,i):
    with np.load(p/f'{i:06}.npz') as z:return z['pos'],z['neg']

def probe():
    table=[];models=[]
    for k in range(5):
        fit=[i for i in IDS if i not in HOLD and FOLD[i]!=k]
        x=[];y=[];w=[];fit_used=[]
        for i in fit:
            a,b=examples(src([k,FOLD[i]]),i)
            if min(len(a),len(b))==0:continue
            fit_used.append(i);x.extend((a,b));y.extend((np.ones(len(a)),np.zeros(len(b))))
            w.extend((np.full(len(a),.5/len(a)),np.full(len(b),.5/len(b))))
        x=np.concatenate(x);y=np.concatenate(y);w=np.concatenate(w)/len(fit_used)
        mu=w@x;sd=np.maximum(np.sqrt(w@(x-mu)**2),1e-5);z=(x-mu)/sd
        def loss(co):
            h=z@co[:-1]+co[-1];err=w*(expit(h)-y)
            return w@(np.logaddexp(0,h)-y*h)+.001*(co[:-1]@co[:-1]),np.r_[z.T@err+.002*co[:-1],err.sum()]
        res=minimize(loss,np.zeros(19),jac=True,method='L-BFGS-B',options=dict(maxiter=180))
        assert res.success,res.message
        models.append(dict(fold=k,fit=fit,contributing_images=fit_used,fit_scenes=sorted({SCENE[i] for i in fit}),mean=mu.tolist(),sd=sd.tolist(),coef=res.x.tolist(),
            sources={str(h):digest(src([k,h])/'complete.json') for h in range(5) if h!=k}))
        for i in IDS:
            if i in HOLD or FOLD[i]!=k:continue
            a,b=examples(src([k]),i);na,nb=len(a),len(b);v=None;ap=None
            if min(na,nb):
                sc=((np.vstack([a,b])-mu)/sd)@res.x[:-1]+res.x[-1]
                v=(rankdata(sc)[:na].sum()-na*(na+1)/2)/(na*nb)
                _,rank=np.unique(-sc,return_inverse=True)
                tp=np.cumsum(np.bincount(rank[:na],minlength=rank.max()+1))/na
                fp=np.cumsum(np.bincount(rank[na:],minlength=rank.max()+1))/nb
                ap=float(np.diff(tp,prepend=0)@(tp/(tp+fp)))
            table.append(dict(index=i,scene=SCENE[i],fold=k,positive=na,negative=nb,auc=v,balanced_ap=ap))
    ids=[r['index'] for r in table];ret=ci(ids,[r['auc'] for r in table])
    write_csv(DEST/'probe/per_image.csv',table);write_json(DEST/'probe/models.json',models)
    write_json(DEST/'probe/summary.json',dict(auc=ret,balanced_ap=ci(ids,[r['balanced_ap'] for r in table]),
        activate_ablation=ret['ci95'][0]>.5,positive=sum(r['positive'] for r in table),negative=sum(r['negative'] for r in table)))
    print('probe',ret,flush=True)

def teacher():
    tab=[r for f in sorted((DEST/'teacher/audit').glob('*.csv')) for r in rows(f)]
    assert len(tab)==683*4*3
    write_csv(DEST/'teacher/per_context.csv',tab)
    unique=[];out={}
    for g in ['weak','supported','confirmed']:
        col=[r for r in tab if r['group']==g];by={}
        for r in col:by.setdefault(int(r['index']),[]).append(r)
        for i,rr in by.items():
            assert len(rr)==4 and len({r['outer'] for r in rr})==4
            unique.append(dict(index=i,scene=SCENE[i],group=g,**{k:sum(int(r[k]) for r in rr) for k in ['n','height','height_only','joint']}))
        rr=[r for r in unique if r['group']==g]
        ids=[r['index'] for r in rr]
        out[g]={k:dict(**ci(ids,[r[k]/r['n'] if r['n'] else np.nan for r in rr]),count=sum(r[k] for r in rr),opportunities=sum(r['n'] for r in rr)) for k in ['height','height_only','joint']}
        scen={}
        for r in rr:scen[r['scene']]=scen.get(r['scene'],0)+r['joint']
        out[g]['positive_scenes']=sum(v>0 for v in scen.values())
        out[g]['positive_images']=sum(r['joint']>0 for r in rr)
        out[g]['largest_five_scene_share']=sum(sorted(scen.values(),reverse=True)[:5])/max(1,sum(scen.values()))
    write_csv(DEST/'teacher/per_image.csv',unique);write_json(DEST/'teacher/summary.json',out)
    print('teacher supported',out['supported'],flush=True)

if __name__=='__main__':{'capabilities':capabilities,'probe':probe,'teacher':teacher}[sys.argv[1]]()

