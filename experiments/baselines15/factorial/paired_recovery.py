"""Post hoc paired analysis for Figure 4. Only aggregate counts leave the GPU."""
import argparse
import json
import os
import torch
from run import HERE, infer, p, load, make_cells, read_final, tensor_digest

CELLS = ['000', '100', '111']


@torch.inference_mode()
def predict(model, state, batch, prompt, device, reference):
    model.restore(state)
    y = batch['y']
    feats = torch.cat([model.representations(p.inputs(batch, slice(i, i+96), device))
                       for i in range(0, len(y), 96)])
    logits = torch.cat([model.head(c, prompt) for c in feats.split(256)])
    assert logits.isfinite().all()
    assert p.metrics(logits, y)['confusion'] == reference['native']['confusion']
    return logits.argmax(1) == y


def run(track, device):
    infer.verify_manifest()
    root = HERE / 'results' / track
    check = json.loads((root/'manifest.json').read_text())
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
    data = {}
    for d in p.EXPERT:
        original = json.loads((root/f'{d}.json').read_text())
        assert original['seal'] == p.sha(root/'manifest.json')
        batch = {k:v.to(device) for k,v in read_final(base, track, d, device).items()}
        y = batch['y']
        assert len(y) == original['trials']
        rows = []
        for s, bank in enumerate(states):
            refs = {**archived[d][s], **original['seeds'][s]}
            correct = {key:predict(model, bank[key], batch, ctx[d], device, refs[key])
                       for key in ['source', d, *CELLS]}
            assert refs['111']['native']['confusion'] == refs['gast_mean/5']['native']['confusion']
            # Each row records the full binary joint correctness distribution, by true class.
            code = sum(correct[key].long() << i for i,key in enumerate(['source',d,*CELLS]))
            counts = torch.bincount(y*32+code, minlength=len(ctx[d][1])*32).view(-1,32)
            assert counts.sum() == len(y)
            rows.append(counts.tolist())
        data[d] = rows
        print(track,d,len(y),'matched',flush=True)
        del batch
    p.dump(HERE/'results/recovery'/f'{track}.json',
           dict(bits=['source','expert',*CELLS],track=track,reference=p.sha(ref),
                factorial=p.sha(root/'manifest.json'),script=p.sha(HERE/'paired_recovery.py'),data=data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tracks',nargs='+',choices=['leaf','cb','reve'])
    parser.add_argument('--gpu',choices=['0','1'],required=True)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = p.device_setup()
    for track in args.tracks:
        run(track,device)
