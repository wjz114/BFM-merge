"""Compare the recalculated CBraMod controls with the sealed tensor digests."""
import json
import torch
from build import TASKS, iso, load, p
from banks import tensor_digest, location

for seed in range(3):
    base, experts = load('cb', seed)
    receipt = json.loads(location('cb', seed).with_suffix('.json').read_text())
    bank = torch.load(location('cb', seed), mmap=True, weights_only=True)
    for threads in (2, 4):
        torch.set_num_threads(threads)
        for method in ('naive', 'gast_mean', 'no_transport'):
            state = iso.merge('cb', base, experts, p.contexts(TASKS, 'cpu'), method)
            ref = bank['states'][receipt['variants'][method + '/5']]
            diff = [float((v - bank['arrays'][ref[k]]).abs().max())
                    for k, v in state.items() if tensor_digest(v) != ref[k]]
            print(seed, threads, method, len(diff), max(diff, default=0.))
