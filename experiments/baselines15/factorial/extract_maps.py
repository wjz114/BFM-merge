"""Post hoc trial maps for the locked GAST models. No fitted readout or label-selected features."""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from run import HERE, infer, p, load, make_cells, read_final, tensor_digest, anchors

OUT = HERE / 'results/maps'
EMOTION = 'EMO_SEED_3_seg4'
CODES = ['000','100','111','expert']


def evidence(head, h, ctx, track):
    """Decompose the real logits and collect the features immediately before their dot products."""
    a = anchors(ctx)
    if track == 'leaf':
        n = head.band_count*head.words
        x = h[:, -n:].reshape(len(h), head.band_count,-1)[:,:,:head.features]
        proj = head.project(x) + head.band_embedding
        q = head.query(a).expand(len(h),-1,-1)
        band, _ = head.attend(q,proj,proj,need_weights=False)
        band = F.layer_norm(band,(96,))
        direct = F.layer_norm(proj,(96,)).flatten(1)
        direct_logits = direct @ head.bands(a).T
        residual = torch.einsum('bch,ch->bc',band,head.readout(a))
        extra = [band.mean(1)]
        layer = head.tower_head
        t = layer.tokens(h[:,:-n])
    else:
        layer = head
        x = torch.cat([h.mean(2),h.var(2,unbiased=False).clamp_min(1e-6).log()],-1)
        t = layer.tokens(x)+layer.chan_emb
        direct = F.layer_norm(layer.spatial_proj(x)+layer.spatial_emb,(layer.d_sp,)).flatten(1)
        direct_logits = direct @ layer.spatial_readout(a).T
        extra = []
    q = layer.query(a).expand(len(h),-1,-1)
    local, w = layer.attention(q,t,t,need_weights=True)
    var = (w @ t.square()-(w @ t).square()).clamp_min(1e-6).log()
    feat = torch.cat([layer.norm(local), F.layer_norm(var,(var.shape[-1],))],-1)
    attention = torch.einsum('bch,ch->bc',feat,layer.readout(a))*2
    pieces = [attention,residual,direct_logits] if track == 'leaf' else [attention,direct_logits]
    logits = sum(pieces)
    torch.testing.assert_close(logits,head(h,ctx),rtol=1.e-5,atol=1.e-5)
    # Equal norm per feature path, average over all candidate queries. No true labels used.
    z = torch.cat([F.normalize(block) for block in [feat.mean(1),*extra,direct]],-1)
    return logits, torch.stack(pieces,1), F.normalize(z)


@torch.inference_mode()
def score(model, state, batch, ctx, track, device, ref):
    model.restore(state)
    y = batch['y']
    feats = torch.cat([model.representations(p.inputs(batch, slice(i,i+96),device))
                       for i in range(0, len(y),96)])
    pieces = [evidence(model.head,x,ctx,track) for x in feats.split(256)]
    logits, branches, z = [torch.cat(items) for items in zip(*pieces)]
    assert p.metrics(logits,y)['confusion'] == ref['native']['confusion']
    return logits.cpu().numpy(), branches.cpu().numpy(), z.cpu().numpy()


def extract(track, device):
    infer.verify_manifest()
    folder = HERE/'results'/track
    manifest = json.loads((folder/'manifest.json').read_text())
    torch.set_num_threads(2 if track=='reve' else 4)
    banks = []
    for s in range(3):
        cells = make_cells(track,s)
        for c in CODES[:-1]:
            assert {k:tensor_digest(v) for k,v in cells[c].items()} == manifest['banks'][s][c]
        banks.append({**{k:cells[k] for k in CODES[:-1]}, 'expert':load(track,s)[1][EMOTION]})
    torch.set_num_threads(2)
    base = p.make_backbone(track).to(device).eval()
    model = p.make_model(track,base,0).to(device).eval()
    ctx = p.contexts(p.TASKS,device)
    original = json.loads(((p.HERE if track=='reve' else p.DUAL)/'results/final'/f'{track}.json').read_text())
    assert list(p.LABELS[EMOTION]) == ['Negative','Neutral','Positive']
    rng = np.random.default_rng(42)
    atlas = {}
    for name in [EMOTION]+[d for d in p.SOURCE+p.EXPERT if d!=EMOTION]:
        batch = {k:v.to(device) for k,v in read_final(base,track,name,device).items()}
        rec = json.loads((folder/f'{name}.json').read_text())
        assert rec['seal']==p.sha(folder/'manifest.json')
        y = batch['y'].cpu().numpy()
        chosen = rng.choice(len(y),size=240,replace=False)
        payload = dict(y=y)
        for s,bank in enumerate(banks):
            for code in (CODES if name==EMOTION else ['111']):
                ref = original[name][s][name] if code=='expert' else rec['seeds'][s][code]
                logits,branches,z = score(model,bank[code],batch,ctx[name],track,device,ref)
                if name==EMOTION:
                    payload[f'{code}_{s}'] = logits
                    payload[f'{code}_{s}_branches'] = branches
                    if s==0:
                        payload[f'{code}_features'] = z
                if code=='111':
                    atlas[f'{name}_{s}'] = z[chosen]
        if name==EMOTION:
            np.savez(OUT/f'{track}_emotion.npz', **payload)
        print(track,name,len(y),'all matched',flush=True)
        del batch
    np.savez(OUT/f'{track}_atlas.npz',**atlas)
    p.dump(OUT/f'{track}_checks.json',dict(tasks=p.SOURCE+p.EXPERT,track=track,
          final_matrices=39,script=p.sha(HERE/'extract_maps.py'),factorial=p.sha(folder/'manifest.json'),
          emotion=p.sha(OUT/f'{track}_emotion.npz'),atlas=p.sha(OUT/f'{track}_atlas.npz')))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tracks',nargs='+',choices=['leaf','cb','reve'])
    parser.add_argument('--gpu',choices=['0','1'],required=True)
    args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    device=p.device_setup()
    for track in args.tracks:
        extract(track,device)
