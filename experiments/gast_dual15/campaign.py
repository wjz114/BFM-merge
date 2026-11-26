"""Exclusive process lock and durable per-dataset receipts for a single release."""
from contextlib import contextmanager
import fcntl
import json
import os
import socket
from data import HERE, OUT, dump, sha

_active=None

def require_final(track,dataset):
    if _active!=(track,dataset):
        raise RuntimeError('Final EEG is available only inside the released scoring unit')

@contextmanager
def claim(track,dataset,release_hash):
    global _active
    directory=OUT/'final'/track
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'{dataset}.claim'
    with path.open('x') as stream:
        json.dump(dict(release=release_hash,host=socket.gethostname(),pid=os.getpid()),stream)
        stream.flush()
        os.fsync(stream.fileno())
    _active=(track,dataset)
    try:
        yield
    finally:
        _active=None

@contextmanager
def exclusive(track):
    directory=OUT/'final'/track
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'campaign.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def final(track,device):
    from release import verify_release
    from evaluate_locked import evaluate
    with exclusive(track):
        if (HERE/'results/final'/f'{track}.json').exists():
            raise FileExistsError('Already scored '+track)
        digest=verify_release()
        evaluate(track,'final',device,release_hash=digest)

if __name__=='__main__':
    import argparse
    from engine import TRACKS,device_setup
    p=argparse.ArgumentParser()
    p.add_argument('tracks',nargs='+',choices=TRACKS)
    args=p.parse_args()
    device=device_setup()
    for track in args.tracks:
        final(track,device)
