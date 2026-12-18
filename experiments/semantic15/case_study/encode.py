"""Encode the prespecified descriptors and verify compatibility with the locked text bank."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from torch.nn.functional import normalize
from data import HERE,ROOT,OUT
from prepare import dump, sha

WORDS=['Left','Right','Foot','Tongue']
DESCRIPTIONS=['Foot: executed movement of both feet, physically contracting the toes.',
              'Foot: imagined movement of both feet, imagining moving without overt movement.']

if __name__=='__main__':
    assert (HERE/'LOCK.md').exists()
    torch.set_num_threads(2)
    folder=OUT/'case_encoder'
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model=AutoModel.from_pretrained(folder,local_files_only=True).eval()
    batch=tok(WORDS+DESCRIPTIONS,return_tensors='pt',padding=True)
    with torch.inference_mode():
        tokens=model(**batch).last_hidden_state
        mask=batch.attention_mask[:,:,None]
        vectors=normalize((tokens*mask).sum(1)/mask.sum(1))
    base=ROOT/'text_embeddings'
    names=(base/'mpnet-base.txt').read_text().splitlines()
    cached=normalize(torch.from_numpy(np.load(base/'mpnet-base.npy')[[names.index(t) for t in WORDS]]).float())
    match=(vectors[:4]*cached).sum(1)
    assert match.min()>.995,match
    path=HERE/'case_study/descriptors.npy'
    np.save(path,vectors[4:].numpy())
    dump(HERE/'case_study/text_manifest.json',dict(texts=DESCRIPTIONS,encoder='all-mpnet-base-v2',
        revision='e8c3b32edf5434bc2275fc9bab85f82640a19130',model_sha=sha(folder/'model.safetensors'),
        minimum_cached_word_cosine=match.min().item(),descriptor_sha=sha(path)))
    print(match.tolist())
