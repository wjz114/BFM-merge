"""Read locked, ordered final predictions for the five arrival specialists and mergers."""
import argparse
import json
import os
import numpy as np
import torch
from run import HERE, infer, p, load, make_cells, read_final, tensor_digest

OUT = HERE / 'results/maps'
CELLS = ('000', '100', '111')


@torch.inference_mode()
def predict(model, state, batch, prompt, device, reference):
    model.restore(state)
    y = batch['y']
    h = torch.cat([model.representations(p.inputs(batch, slice(i, i+96), device))
                   for i in range(0, len(y), 96)])
    logits = torch.cat([model.head(chunk, prompt) for chunk in h.split(256)])
    assert logits.isfinite().all()
    assert p.metrics(logits, y)['confusion'] == reference['native']['confusion']
    return logits.cpu().numpy()


def extract(track, device):
    infer.verify_manifest()
    root = HERE / 'results' / track
    sealed = root / 'manifest.json'
    check = json.loads(sealed.read_text())
    torch.set_num_threads(2 if track == 'reve' else 4)
    states = []
    for s in range(3):
        source, experts = load(track, s)
        cells = make_cells(track, s)
        for code in CELLS:
            assert check['banks'][s][code] == {k:tensor_digest(w) for k,w in cells[code].items()}
        states.append({'source':source, **experts, **{code:cells[code] for code in CELLS}})
    torch.set_num_threads(2)
    base = p.make_backbone(track).to(device).eval()
    model = p.make_model(track, base, 0).to(device).eval()
    ctx = p.contexts(p.TASKS, device)
    ref = (p.HERE if track == 'reve' else p.DUAL)/'results/final'/f'{track}.json'
    archived = json.loads(ref.read_text())
    audit = json.loads((HERE / 'results/recovery' / f'{track}.json').read_text())
    assert audit['factorial'] == p.sha(sealed) and audit['reference'] == p.sha(ref)
    payload = {}
    for d in p.EXPERT:
        original = json.loads((root/f'{d}.json').read_text())
        assert original['seal'] == p.sha(sealed)
        batch = {k:v.to(device) for k,v in read_final(base, track, d, device).items()}
        y = batch['y'].cpu().numpy()
        assert len(y) == original['trials']
        payload[d + '_y'] = y
        payload[d + '_labels'] = np.asarray(p.LABELS[d])
        for s, bank in enumerate(states):
            refs = {**archived[d][s], **original['seeds'][s]}
            logits = np.stack([predict(model, bank[key], batch, ctx[d], device, refs[key])
                               for key in ['source', d, *CELLS]])
            bits = ((logits.argmax(-1) == y) * (1 << np.arange(5))[:, None]).sum(0)
            counts = np.bincount(y * 32 + bits, minlength=logits.shape[-1] * 32).reshape(-1, 32)
            np.testing.assert_array_equal(counts, audit['data'][d][s])
            payload[f'{d}_{s}'] = logits
        print(track, d, len(y), p.LABELS[d], 'matched', flush=True)
        del batch
    path = OUT / f'{track}_arrivals.npz'
    np.savez(path, **payload)
    p.dump(OUT / f'{track}_arrivals.json', dict(track=track, tasks=p.EXPERT, matrices=75,
           methods=['source','expert',*CELLS], sha=p.sha(path), factorial=p.sha(sealed),
           script=p.sha(HERE/'extract_arrivals.py')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tracks', nargs='+', choices=['leaf','cb','reve'])
    parser.add_argument('--gpu', choices=['0','1'], required=True)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = p.device_setup()
    OUT.mkdir(exist_ok=True, parents=True)
    for track in args.tracks:
        extract(track, device)
