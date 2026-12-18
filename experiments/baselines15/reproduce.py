"""Use the original four-thread CPU bank builder for the dual-backbone runs."""
import argparse
import os
import torch
import run_dev

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('track', choices=['leaf', 'cb'])
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = '0' if args.track == 'leaf' else '1'
    device = run_dev.p.device_setup()
    run_dev.RESULTS = run_dev.RESULTS / 'dual4'
    original = run_dev.build

    def build_four_threads(*args):
        torch.set_num_threads(4)
        try:
            return original(*args)
        finally:
            torch.set_num_threads(2)

    run_dev.build = build_four_threads
    run_dev.run(args.track, device)
