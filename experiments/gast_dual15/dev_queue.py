"""Evaluate each complete three-seed bank as GPUs become available."""
import time
from banks import location
from data import HERE
from engine import device_setup
from evaluate_locked import evaluate

if __name__=='__main__':
    device=device_setup()
    for track in ('cb','leaf','frozen','top','tokenizer'):
        while not all(location(track,s).with_suffix('.json').exists() for s in range(3)):
            time.sleep(8)
        if not (HERE/'results/dev'/f'{track}.json').is_file():
            evaluate(track,'val',device)
