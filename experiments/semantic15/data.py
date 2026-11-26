"""Experiment-local development splits and immutable self-supervised token cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from LEAF import Tower
from load_config import build_model_config, load_targets, load_yaml

DATA = Path('/home/jingzhou/data/LEAF/Downstream')
CKPT = ROOT.parents[1] / 'LEAF/checkpoints/leaf-v1.0-pretrain.ckpt'
DIGEST = 'bd5c29ddc047d0765fe72cbd4ee5e95b2bba37dd8632c2bfd31185fc010163ee'
OUT = HERE / 'outputs'
SOURCE = ['MI_OpenBMI','MI_Cho2017','EMO_SEED_4_seg4','EMO_SEED_5_seg4','SSVEP_OpenBMI']
EXPERT = ['MI_BCIC_IV2a','MI_BCIC_Upperlimb','EMO_SEED_3_seg4','Workload','ADHD_AliMotie']
OOD = ['MI_HighGamma','MI_PhysioNet','MI_ShanghaiU','MI_Shin2017A','MI_Weibo2014']
LABELS = {k:v for k,v in load_targets().items() if k in SOURCE+EXPERT+OOD}
LABELS.update(MI_HighGamma=['Left','Right'],MI_Weibo2014=['Left','Right'],MI_ShanghaiU=['Left','Right'])
TRAIN_SUBS = dict(MI_OpenBMI=42,MI_Cho2017=40,SSVEP_OpenBMI=42,MI_HighGamma=10,MI_BCIC_IV2a=7,
                  MI_BCIC_Upperlimb=11,Workload=32,MI_PhysioNet=80,MI_ShanghaiU=20,MI_Shin2017A=22)


WEIBO_DEV = ('S01','S02','S03','S04','S05')
WEIBO_FINAL = ('S06','S07','S08','S09','S10')


# The source and selected experts were trained independently in the earlier checkout.
OLD = ROOT.parent/'clean-semantic-16'/'experiments/semantic16'
TASKS = SOURCE + EXPERT + OOD
