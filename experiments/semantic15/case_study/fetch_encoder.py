"""Download the pinned public text model used only to encode case-study descriptors."""
from pathlib import Path
from urllib.request import urlopen
import shutil
import time

REV='e8c3b32edf5434bc2275fc9bab85f82640a19130'
DEST=Path(__file__).resolve().parents[1]/'outputs/case_encoder'
if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    for name in ['config.json','tokenizer.json','tokenizer_config.json','model.safetensors']:
        path=DEST/name
        if path.exists():
            continue
        url=f'https://huggingface.co/sentence-transformers/all-mpnet-base-v2/resolve/{REV}/{name}?download=true&v={int(time.time())}'
        with urlopen(url,timeout=90) as src,path.with_suffix('.part').open('wb') as dst:
            shutil.copyfileobj(src,dst)
        path.with_suffix('.part').replace(path)
        print(name,path.stat().st_size,flush=True)
