"""Check whether held-scene disagreement locates harmful image-wide corrections. No fits."""
from itertools import combinations

from audit import BASE, OUT, FOLD, HOLD, IDS, SCENE, STRENGTH, ci, digest, np, obj, rows, write_csv, write_json


def axis_weights(source, dest):
    x = (np.arange(dest) + .5) * source / dest - .5
    left = np.floor(x).astype(int)
    frac = x - left
    return (np.bincount(left.clip(0, source-1), weights=1-frac, minlength=source) +
            np.bincount((left+1).clip(0, source-1), weights=frac, minlength=source)) / dest


def read_estimates(path, excluded):
    eligible = [i for i in IDS if i not in HOLD]
    held = [i for i in eligible if FOLD[i] in excluded]
    fit = sorted(set(eligible) - set(held))
    info = obj(path.with_suffix('.json'))
    assert info['fit'] == fit and info['held'] == held
    assert not {SCENE[i] for i in fit} & {SCENE[i] for i in held}
    assert digest(path) == info['field_sha'] and digest(path.with_suffix('.pt')) == info['weight_sha']
    with np.load(path) as f:
        assert f['indices'].tolist() == held
        grid = f['grid'].astype('d')
        assert grid.shape == (len(held), 35, 46)
        mean = np.einsum('nij,i,j->n', grid, axis_weights(35,480), axis_weights(46,640))
        scale = np.log(f['scale'].reshape(-1).astype('d'))
    return {i:(s, h) for i, s, h in zip(held, scale, mean)}, info['field_sha']


def main():
    records = rows(OUT / 'per_image.csv')
    indices = [int(r['index']) for r in records]
    assert indices == sorted(set(IDS) - HOLD)
    main_fit, subfits, sources = {}, {i:[] for i in indices}, {}
    for k in range(5):
        path = BASE / ('spatial/inner.npz' if k == 0 else f'round2/spatial/restricted_{k}.npz')
        estimates, sources[str(k)] = read_estimates(path, [k])
        main_fit.update(estimates)
    for k, h in combinations(range(5), 2):
        estimates, sources[f'{k}{h}'] = read_estimates(BASE / f'round2/spatial/restricted_{k}{h}.npz', [k,h])
        for i, (log_camera, field_mean) in estimates.items():
            subfits[i].append(log_camera + STRENGTH * field_mean)
    base = np.array([float(r['field_mean']) for r in records])
    assert np.allclose(base, [main_fit[i][1] for i in indices], atol=2e-7, rtol=0)
    assert all(len(subfits[i]) == 4 for i in indices)
    proposed = np.median([subfits[i] for i in indices], axis=1)
    camera = np.array([main_fit[i][0] for i in indices])
    correction = STRENGTH * base
    # Only attenuate the image-wide residual toward camera, by at most the
    # disagreement with the four withheld-scene fits. Keep the spatial field.
    gap = np.sign(correction) * (camera + correction - proposed)
    amount = np.minimum(np.maximum(gap, 0), np.abs(correction))
    movement = -np.sign(correction) * amount
    # Match sum of absolute log changes within outer fold and input-magnitude quintile.
    # The comparator uses covariates alone. Bootstrap conditions on these stored controls.
    control = np.zeros(len(indices))
    groups = np.full(len(indices), -1, int)
    max_mismatch = 0.
    for k in range(5):
        fold = np.flatnonzero([FOLD[i] == k for i in indices])
        for q, loc in enumerate(np.array_split(fold[np.argsort(abs(correction[fold]),kind='stable')], 5)):
            scale = amount[loc].sum() / abs(correction[loc]).sum()
            control[loc] = -scale * correction[loc]
            max_mismatch = max(max_mismatch, float(abs(abs(control[loc]).sum()-amount[loc].sum())))
            groups[loc] = 5*k+q
    assert np.min(groups) == 0 and max_mismatch < 1e-12
    # Positive slope times positive movement means increasing loss. This is an
    # infinitesimal directional test, so nonlinear performance is still unknown.
    assert np.all(base != 0)
    slope = np.array([float(r['d_mean']) for r in records]) / base
    treatment, matched = slope * movement, slope * control
    delta = np.array([float(r['M'])-float(r['camera']) for r in records])
    tail = np.argsort(-delta, kind='stable')[:int(np.ceil(len(records)*.1))]
    result = dict(images=len(indices), scenes=len({SCENE[i] for i in indices}),
        diagnosis='First derivative of mean AbsRel along attenuation toward subfit median, local field held fixed. No new candidate scoring.',
        control='Constant fraction of the image-wide correction in each of 25 fold and input-magnitude groups, matched in absolute log-depth movement.',
        source_hashes=sources, inputs=digest(OUT/'per_image.csv'), audit_source=digest(OUT/'disagreement.py'),
        max_amount_mismatch=max_mismatch, affected=int(np.sum(amount > 0)),
        mean_abs_log_change=float(amount.mean()), directional=ci(indices, treatment),
        control_directional=ci(indices, matched), versus_control=ci(indices, treatment-matched),
        tail_versus_control=ci(np.array(indices)[tail], (treatment-matched)[tail]),
        tail_standalone=ci(np.array(indices)[tail], treatment[tail]),
        fold_directional=[float((treatment-matched)[groups//5 == k].mean()) for k in range(5)])
    # Set before scoring: a directional pilot merits the finite comparison only
    # if it beats matched attenuation on mean, or on the fixed failure tail with
    # mean noninferiority. Historical tail margin is .002, mean margin here is .0005.
    result['mean_signal'] = bool(result['directional']['mean'] < 0 and result['versus_control']['ci95'][1] < 0)
    result['tail_signal'] = bool(result['tail_versus_control']['mean'] <= -.002 and
        result['tail_versus_control']['ci95'][1] < 0 and result['directional']['ci95'][1] <= .0005)
    rows_out = [dict(index=i, scene=SCENE[i], fold=FOLD[i], magnitude_group=int(groups[j]%5),
                     camera=float(camera[j]), main_log_scale=float(camera[j]+correction[j]),
                     subfit_median=float(proposed[j]), global_shift=float(movement[j]),
                     matched_shift=float(control[j]), absrel_slope=float(slope[j]),
                     directional=float(treatment[j]), control_directional=float(matched[j]))
                for j, i in enumerate(indices)]
    write_csv(OUT/'disagreement_per_image.csv', rows_out)
    result['per_image_sha256'] = digest(OUT/'disagreement_per_image.csv')
    write_json(OUT/'disagreement.json', result)


if __name__ == '__main__':
    main()
