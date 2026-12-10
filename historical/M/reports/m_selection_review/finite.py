"""Score exactly the one pre-specified finite shift, its matched control, and M."""
from audit import BASE, OUT, DATA_PATH, EVAL_CROP, SCENE, FOLD, HOLD, IDS, METRICS, SEALS, MAX_DEPTH_M, MIN_DEPTH_M
from audit import ci, digest, hashlib, h5py, np, obj, rows, write_csv, write_json


def metrics(pred, gt):
    clipped = np.clip(pred, MIN_DEPTH_M, MAX_DEPTH_M)
    error = np.abs(clipped - gt)
    return dict(abs_rel=float(np.mean(error/gt)), rmse_m=float(np.sqrt(np.mean(error**2))),
                delta1=float(np.mean(np.maximum(clipped/gt, gt/clipped) < 1.25)), mae_m=float(np.mean(error)))


def tail_samples(values, multiplicity):
    order = np.argsort(-values, kind='stable')
    freq = multiplicity[:, order]
    k = (freq.sum(axis=1) + 9) // 10
    before = np.cumsum(freq, axis=1) - freq
    included = np.minimum(freq, np.maximum(k[:, None]-before, 0))
    assert np.array_equal(included.sum(axis=1), k)
    return (included @ values[order])/k


def report_tail(arrays, indices, base, seed, replicates):
    scenes, inv = np.unique([SCENE[i] for i in indices], return_inverse=True)
    draws = np.random.default_rng(seed).multinomial(len(scenes), np.full(len(scenes), 1/len(scenes)), replicates)
    freq = np.vstack([np.ones((1,len(indices)),dtype=int), draws[:, inv]])
    samples = {}
    for k in ('M', 'attenuated', 'amount'):
        delta = arrays[k, 'abs_rel'] - base
        result = tail_samples(delta, freq)
        for j in (0, 1, replicates):
            copied = np.repeat(delta, freq[j]); size=(len(copied)+9)//10
            assert np.isclose(result[j], np.sort(copied)[-size:].mean(), rtol=1e-12, atol=1e-14)
        samples[k] = result
    out = {k:float(v[0]) for k,v in samples.items()}
    for k in ('M','amount'):
        v = samples['attenuated'] - samples[k]
        out[f'attenuated-{k}'] = dict(mean=float(v[0]), ci95=np.quantile(v[1:], [.025,.975]).tolist())
    return out


def main():
    protocol_path = OUT/'finite_protocol.json'
    protocol = obj(protocol_path)
    source = obj(OUT/'disagreement.json')
    assert digest(OUT/'disagreement_per_image.csv') == source['per_image_sha256']
    assert source['mean_signal'] or source['tail_signal']
    forecast = {int(r['index']):r for r in rows(OUT/'disagreement_per_image.csv')}
    first = {int(r['index']):r for r in rows(OUT/'per_image.csv')}
    indices = sorted(set(IDS)-HOLD)
    assert indices == sorted(forecast) == sorted(first) and len(indices) == 683
    seals = {int(r['index']):r['M'] for r in rows(SEALS)}
    archive = {(int(r['index']),r['method']):r for r in rows(METRICS) if r['method'] in ('B','R','M')}
    scores = []
    with h5py.File(DATA_PATH, 'r') as ds:
        for i in indices:
            with np.load(BASE/'round2/banks'/f'restricted_{FOLD[i]}'/f'{i:06}.npz') as f:
                m = f['M']
            assert hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest() == seals[i]
            g = ds['depths'][i].T[EVAL_CROP].astype('d')
            mask = np.isfinite(g) & (g>MIN_DEPTH_M) & (g<MAX_DEPTH_M)
            gt, mv = g[mask], m[EVAL_CROP][mask]
            record = dict(index=i,scene=SCENE[i],fold=FOLD[i],valid=len(gt))
            for method, shift in (('M',0.), ('attenuated',float(forecast[i]['global_shift'])),
                                  ('amount',float(forecast[i]['matched_shift']))):
                prediction = mv * np.exp(shift)
                for k, v in metrics(prediction, gt).items():
                    record[f'{method}_{k}'] = v
                    if method == 'M':
                        assert abs(v-float(archive[i, 'M'][k])) < 2e-7
                record[f'{method}_abs_shift_m'] = float(np.mean(abs(prediction-mv)))
            scores.append(record)
    arrays = {}
    for k in ('abs_rel','rmse_m','delta1','mae_m'):
        for tag in ('M','amount','attenuated'):
            arrays[tag,k] = np.array([r[f'{tag}_{k}'] for r in scores])
        for tag in ('B','R'):
            arrays[tag,k] = np.array([float(archive[i,tag][k]) for i in indices])
    summary = dict(images=len(indices), scenes=len({SCENE[i] for i in indices}),
        hashes={p.name:digest(p) for p in (protocol_path,OUT/'finite.py',OUT/'disagreement_per_image.csv',OUT/'per_image.csv',METRICS,SEALS) if p != METRICS},
        historical_scores_sha256=digest(METRICS),
        metrics={tag:{k:float(v.mean()) for (name,k),v in arrays.items() if name==tag} for tag in ('R','B','M','amount','attenuated')})
    summary['finite_differences'] = {}
    for ref in ('M','amount','B','R'):
        summary['finite_differences'][ref] = {k:ci(indices, arrays['attenuated',k]-arrays[ref,k])
                                             for k in ('abs_rel','rmse_m','delta1','mae_m')}
    for ref in ('B','camera'):
        values = np.array([float(first[i][ref]) for i in indices])
        summary[f'tail_vs_{ref}'] = report_tail(arrays, indices, values, protocol['bootstrap']['seed'],protocol['bootstrap']['replicates'])
    summary['realized_mean_abs_change_m_before_clipping'] = {
        tag:float(np.mean([r[f'{tag}_abs_shift_m'] for r in scores])) for tag in ('amount','attenuated')}
    thresholds = protocol['all_required_for_further_work']
    tail = summary['tail_vs_B']['attenuated-M']
    pairs = summary['finite_differences']
    checks = dict(tail_vs_M=tail['mean'] <= thresholds['tail_vs_M']['mean_at_most'] and
                  tail['ci95'][1] < thresholds['tail_vs_M']['upper_CI_strictly_below'],
                  absrel_vs_M=pairs['M']['abs_rel']['ci95'][1] <= thresholds['absrel_vs_M']['upper_CI_at_most'],
                  absrel_vs_amount_control=pairs['amount']['abs_rel']['ci95'][1] < thresholds['absrel_vs_amount_control']['upper_CI_strictly_below'])
    summary['checks'], summary['advance'] = checks, all(checks.values())
    write_csv(OUT/'finite_per_image.csv',scores)
    summary['per_image_sha256'] = digest(OUT/'finite_per_image.csv')
    write_json(OUT/'finite.json', summary)


if __name__ == '__main__':
    main()
