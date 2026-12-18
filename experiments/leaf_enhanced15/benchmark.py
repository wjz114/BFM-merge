"""Same-device forward-only comparison with the trained seed-0 endpoint."""
import copy
import statistics
import time

import torch

from experiment import (DUAL, OUT, SOURCE, EXPERT, TASKS, Original, SingleModel, setup,
                        causal_mid, forward_mid10, dump, e)
from evaluate import RESULTS, build_states
from banks import nbytes, storage, tensor_digest


def count_single(prefix, model, ctx):
    early = {k:v for k,v in prefix.state_dict().items()
             if k.startswith(('tokenizer.', 'in_proj.')) or k=='pos_embedding' or
             (k.startswith('layers.') and int(k.split('.')[1]) < 10)}
    embeddings = {tensor_digest(row):row for d in TASKS for row in (ctx[d][0],*ctx[d][1])}
    return nbytes(early)+nbytes(model.top.state_dict())+nbytes(model.head.state_dict())+nbytes(embeddings)


def run():
    device = e.device_setup()
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(12)
    base, single = setup('single', device)
    dual = Original('leaf', base, 0).to(device).eval()
    enhanced = SingleModel('leaf', base, 0).to(device).eval()
    fused = copy.deepcopy(base)
    fused.tokenizer = single.tokenizer
    ctx = e.contexts(TASKS, 'cpu')
    for mode, model in [('dual',dual), ('single',enhanced)]:
        states = build_states(mode, 0, ctx)
        model.restore(states['gast_mean/5'])
    memory = {'single':count_single(single, enhanced, ctx), 'dual':storage('leaf', {}, ctx)[0]}
    assert memory['dual'] == 83227592
    tables = e.contexts(TASKS, device)
    results = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                   tensor_bytes=memory, timings=[])
    options = {'dual':(base, forward_mid10, dual), 'single':(single, causal_mid, enhanced),
               'dual_fused':(fused, forward_mid10, dual)}
    with torch.inference_mode():
        for name, samples in [('MI_BCIC_IV2a',800), ('ADHD_AliMotie',2000)]:
            for batch in [1, 64]:
                x = torch.randn(batch, 65, samples, device=device)
                def forward(mode):
                    tower, encode, m = options[mode]
                    return m((encode(tower, x), e.spectral_features(x,200)), tables[name])
                check = {k:forward(k) for k in options}
                assert all(v.isfinite().all() for v in check.values())
                error = float((check['dual'] - check['dual_fused']).abs().max())
                torch.testing.assert_close(check['dual'], check['dual_fused'], atol=1e-4, rtol=1e-4)
                for _ in range(12):
                    for key in options:
                        forward(key)
                durations = {k: [] for k in options}
                order = list(options)
                for i in range(36):
                    for key in order[i%3:]+order[:i%3]:
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        forward(key)
                        torch.cuda.synchronize()
                        durations[key].append(1000*(time.perf_counter()-start))
                row = dict(dataset=name,batch=batch,samples=samples,dual_fusion_max_logit_error=error,
                           median_ms={k:statistics.median(v) for k,v in durations.items()})
                print(row)
                results['timings'].append(dict(**row, raw_ms=durations))
    RESULTS.mkdir(exist_ok=True)
    dump(RESULTS/'benchmark.json',results)


if __name__ == '__main__':
    run()
