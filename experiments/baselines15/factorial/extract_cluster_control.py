"""Recover the matched S=0, P=T=1 logits for the REVE cluster panels."""
import json

import numpy as np
import torch

from extract_arrivals import OUT, predict
from run import HERE, infer, make_cells, p, read_final, tensor_digest

TASKS = ('EMO_SEED_3_seg4', 'MI_BCIC_IV2a', 'MI_BCIC_Upperlimb')


def extract():
    device = p.device_setup()
    infer.verify_manifest()
    directory = HERE / 'results/reve'
    manifest = directory / 'manifest.json'
    sealed = json.loads(manifest.read_text())
    receipt = json.loads((OUT / 'reve_arrivals.json').read_text())
    assert receipt['factorial'] == p.sha(manifest)
    assert receipt['sha'] == p.sha(OUT / 'reve_arrivals.npz')
    reference_index = receipt['methods'].index('111')
    banks = []
    for seed in range(3):
        cells = make_cells('reve', seed)
        for code in ('011', '111'):
            digests = {k: tensor_digest(v) for k, v in cells[code].items()}
            assert digests == sealed['banks'][seed][code]
        for key, value in cells['111'].items():
            if not (key.startswith('head.') and value.ndim == 2 and value.shape[1] == 768):
                assert torch.equal(value, cells['011'][key]), key
        banks.append((cells['011'], cells['111']))

    base = p.make_backbone('reve').to(device).eval()
    model = p.make_model('reve', base, 0).to(device).eval()
    ctx = p.contexts(p.TASKS, device)
    payload = dict(arrivals_sha=receipt['sha'], factorial_sha=receipt['factorial'])
    with np.load(OUT / 'reve_arrivals.npz') as cache:
        for task in TASKS:
            record = json.loads((directory / f'{task}.json').read_text())
            assert record['seal'] == receipt['factorial']
            batch = {k: v.to(device) for k, v in read_final(base, 'reve', task, device).items()}
            np.testing.assert_array_equal(batch['y'].cpu().numpy(), cache[task + '_y'])
            np.testing.assert_array_equal(p.LABELS[task], cache[task + '_labels'])
            max_error = 0.0
            for seed, (off, full) in enumerate(banks):
                ref = record['seeds'][seed]
                key = f'{task}_{seed}'
                original = predict(model, full, batch, ctx[task], device, ref['111'])
                cached = cache[key][reference_index]
                # Require identical decisions even when GPU roundoff differs near zero.
                np.testing.assert_array_equal(original.argmax(-1), cached.argmax(-1))
                np.testing.assert_allclose(original, cached, rtol=1e-5, atol=5e-5)
                max_error = max(max_error, float(np.abs(original - cached).max()))
                payload[key] = predict(model, off, batch, ctx[task], device, ref['011'])
            print(task, len(batch['y']), 'trials, matched 011 and 111 across three seeds,',
                  'max 111 logit difference', max_error, flush=True)
            del batch
    np.savez(OUT / 'reve_without_semantic_fit.npz', **payload)


if __name__ == '__main__':
    extract()
