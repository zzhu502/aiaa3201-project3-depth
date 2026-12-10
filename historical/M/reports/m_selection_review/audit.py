"""Read-only attribution of the frozen M predictions on the 683-image research split."""
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BASE = ROOT / 'direction_bc_integration'
sys.path[:0] = [str(ROOT / 'scripts'), str(BASE), str(BASE / 'round3')]
from analysis import ci
from nyu_data import DATA_PATH
from nyu_metrics import EVAL_CROP, IMAGE_SHAPE, MAX_DEPTH_M, MIN_DEPTH_M
from study_io import FOLD, HOLD, IDS, SCENE, digest, obj, raw_path, rows, write_csv, write_json

STRENGTH = 0.75
RADIUS = 0.25
METRICS = BASE / 'round3/results/restricted/per_image.csv'
SEALS = BASE / 'round4/proposals.csv'


def field_parts(raw, camera_scale, released):
    """Decompose the deployed, post-tanh log field on the entire image, before masking."""
    camera = raw.astype(np.float64) * camera_scale
    assert camera.shape == released.shape == IMAGE_SHAPE
    assert np.all(np.isfinite(camera) & (camera > 0))
    field = np.log(released / camera) / STRENGTH
    assert np.max(np.abs(field)) < 0.25001
    mean = float(np.mean(field))
    centered = field - mean
    reconstructed = camera * np.exp(STRENGTH * (mean + centered))
    assert np.allclose(reconstructed, released, rtol=2e-14, atol=0)
    return camera, mean, centered


def sensitivity(pred, gt, mean, local):
    """Slope at M and a uniform bound for any two common strengths in [0.5, 1]."""
    low, high = MIN_DEPTH_M, MAX_DEPTH_M
    ratio = pred / gt
    at_m = np.abs(np.clip(pred, low, high) / gt - 1)
    slope = np.sign(ratio - 1) * ratio * ((pred > low) & (pred < high))
    span = RADIUS * (abs(mean) + np.abs(local))
    # For each pixel, maximize the shortfall below the tangent over [-span, span].
    # Between clipping boundaries and the zero-error point the loss is constant
    # or +/- an exponential. Its derivative can equal the tangent slope only at 0
    # or on a constant segment. Endpoints, the three kinks, and 0 suffice.
    slack = np.zeros_like(pred)
    for delta in (-span, span, np.clip(np.log(low / pred), -span, span),
                  np.clip(np.log(high / pred), -span, span),
                  np.clip(np.log(gt / pred), -span, span)):
        loss = np.abs(np.clip(pred * np.exp(delta), low, high) / gt - 1)
        slack = np.maximum(slack, at_m + slope * delta - loss)
    return dict(d_mean=float(mean * slope.mean()), d_local=float(np.mean(slope * local)),
                tangent_slack=float(slack.mean()))


def evaluate(index, released, raw, scale, strict, gt, archive):
    camera, mean, local = field_parts(raw, scale, released)
    crop_gt = gt[EVAL_CROP].astype(np.float64)
    valid = np.isfinite(crop_gt) & (crop_gt > MIN_DEPTH_M) & (crop_gt < MAX_DEPTH_M)
    gt_valid = crop_gt[valid]
    camera_valid = camera[EVAL_CROP][valid]
    local_valid = local[EVAL_CROP][valid]
    m_valid = released[EVAL_CROP][valid]
    raw_valid = raw[EVAL_CROP][valid].astype(np.float64)
    depths = dict(R=raw_valid, B=raw_valid * strict, camera=camera_valid,
                  mean_only=camera_valid * np.exp(STRENGTH * mean),
                  local_only=camera_valid * np.exp(STRENGTH * local_valid), M=m_valid)
    record = dict(index=index, scene=SCENE[index], fold=FOLD[index], valid=int(valid.sum()),
                  field_mean=mean, field_local_rms=float(np.sqrt(np.mean(local ** 2))))
    for tag, prediction in depths.items():
        clipped = np.clip(prediction, MIN_DEPTH_M, MAX_DEPTH_M)
        record[tag] = float(np.mean(np.abs(clipped - gt_valid) / gt_valid))
    for tag in ('R', 'B', 'M'):
        old = archive[index, tag]
        assert int(old['gt_valid_pixels']) == record['valid']
        assert abs(record[tag] - float(old['abs_rel'])) < 2e-7, (index, tag, record[tag], old['abs_rel'])
    record.update(sensitivity(m_valid, gt_valid, mean, local_valid))
    return record


def main():
    eligible = sorted(set(IDS) - HOLD)
    assert len(eligible) == 683 and len({SCENE[i] for i in eligible}) == 219
    archive = {(int(r['index']), r['method']): r for r in rows(METRICS) if r['method'] in ('R', 'B', 'M')}
    seals = {int(r['index']): r['M'] for r in rows(SEALS)}
    assert set(seals) == set(eligible) and len(archive) == 3 * len(eligible)
    records, inputs = [], {}
    with h5py.File(DATA_PATH, 'r') as ds:
        for fold in range(5):
            held = [i for i in eligible if FOLD[i] == fold]
            fit = [i for i in eligible if FOLD[i] != fold]
            field = BASE / ('spatial/inner.npz' if fold == 0 else f'round2/spatial/restricted_{fold}.npz')
            bank = BASE / 'round2/banks' / f'restricted_{fold}'
            info, signature = obj(field.with_suffix('.json')), obj(bank / 'inputs.json')
            assert info['fit'] == signature['fit'] == fit and info['held'] == signature['held'] == held
            assert not {SCENE[i] for i in fit} & {SCENE[i] for i in held}
            assert digest(field) == info['field_sha'] == signature['field']
            assert digest(field.with_suffix('.pt')) == info['weight_sha']
            with np.load(field) as f:
                assert f['indices'].tolist() == held
                scales = f['scale'].flatten().tolist()
            assert len(scales) == len(held)
            inputs[fold] = dict(field=info['field_sha'], weight=info['weight_sha'],
                                bank_manifest=digest(bank / 'inputs.json'), fit=len(fit), held=len(held))
            for i, scale in zip(held, scales):
                with np.load(bank / f'{i:06}.npz') as item:
                    m = item['M']
                assert hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest() == seals[i]
                records.append(evaluate(i, m, np.load(raw_path(i)), scale, info['scalar'], ds['depths'][i].T, archive))
            print(f'Fold {fold}: {len(held)} archived predictions verified', flush=True)
    records.sort(key=lambda r: r['index'])
    assert [r['index'] for r in records] == eligible
    def col(k):
        return np.array([r[k] for r in records])
    summary = dict(images=len(eligible), scenes=len(set(col('scene'))), folds=inputs,
                   alpha=STRENGTH, alpha_box=[STRENGTH-RADIUS, STRENGTH+RADIUS],
                   input_sha256={str(p.relative_to(ROOT)): digest(p) for p in (METRICS, SEALS, Path(__file__))})
    arms = ('R', 'B', 'camera', 'mean_only', 'local_only', 'M')
    summary['absrel'] = {k: float(col(k).mean()) for k in arms}
    summary['differences'] = {}
    for treatment, control in [('camera','B'), ('mean_only','camera'), ('local_only','camera'),
                               ('M','mean_only'), ('M','local_only'), ('M','camera'), ('M','B'), ('M','R')]:
        change = col(treatment) - col(control)
        summary['differences'][f'{treatment}-{control}'] = dict(**ci(eligible, change),
            improved=int((change < 0).sum()), worse=int((change > 0).sum()),
            fold_means=[float(change[col('fold') == k].mean()) for k in range(5)])
    summary['sensitivity'] = {k: ci(eligible, col(k)) for k in ('d_mean', 'd_local', 'tangent_slack')}
    summary['common_strength_max_possible_gain_bound'] = float(
        RADIUS * (abs(col('d_mean').mean()) + abs(col('d_local').mean())) + col('tangent_slack').mean())
    summary['tail'] = {}
    for reference in ('camera', 'B'):
        delta = col('M') - col(reference)
        ix = np.argsort(-delta, kind='stable')[:int(np.ceil(len(delta) * .1))]
        summary['tail'][reference] = dict(n=len(ix), scenes=len(set(col('scene')[ix])),
            mean_M_minus_reference=float(delta[ix].mean()),
            mean_only_minus_camera=float((col('mean_only')-col('camera'))[ix].mean()),
            M_minus_mean_only=float((col('M')-col('mean_only'))[ix].mean()),
            camera_minus_B=float((col('camera')-col('B'))[ix].mean()),
            d_mean=float(col('d_mean')[ix].mean()), d_local=float(col('d_local')[ix].mean()))
    write_csv(OUT / 'per_image.csv', records)
    summary['per_image_sha256'] = digest(OUT / 'per_image.csv')
    write_json(OUT / 'audit.json', summary)


if __name__ == '__main__':
    main()
