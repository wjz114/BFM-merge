"""Locked Figure 3 reductions from sites/gast-fieldguide/build_trajectories.py.

Keep the original task order and seed pairing. Resolve the experiment directory
inside this checkout so the website is optional.
"""
import json
import statistics as st
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SOURCE = ["MI_OpenBMI", "MI_Cho2017", "EMO_SEED_4_seg4", "EMO_SEED_5_seg4", "SSVEP_OpenBMI"]
ARRIVAL = ["MI_BCIC_IV2a", "MI_BCIC_Upperlimb", "EMO_SEED_3_seg4", "Workload", "ADHD_AliMotie"]
TASKS = SOURCE + ARRIVAL
TRACKS = {"leaf": "LEAF", "cb": "CBraMod", "reve": "REVE-base"}
ENDPOINT = {"router_max_prob", "router_max_margin", "router_min_entropy", "router_prompt_sim", "ensemble_6x"}
METRICS = {
    "ten": ("Fixed 10-task macro BAcc", "BAcc (%)", range(6)),
    "retention": ("Retention: original five source tasks", "BAcc (%)", range(6)),
    "plasticity": ("Plasticity: newly arrived task", "BAcc (%)", range(1, 6)),
    "fwt": ("Forward transfer: not-yet-arrived tasks", "Change vs Source0 (pp)", range(5)),
    "bwt": ("Backward transfer: previously arrived tasks", "Change vs score at arrival (pp)", range(2, 6)),
}


def load(track):
    strengthened = json.loads((EXP / "icml_strengthen15/results/final" / f"{track}.json").read_text())
    dual = {} if track == "reve" else json.loads((EXP / "gast_dual15/results/final" / f"{track}.json").read_text())
    return {d: [{**(dual[d][s] if dual else {}), **strengthened[d][s]} for s in range(3)] for d in TASKS}


def bacc(raw, d, seed, key):
    return 100 * raw[d][seed][key]["native"]["bacc"]


def score(raw, method, k, d, seed):
    if method in ENDPOINT:
        if k != 5:
            raise ValueError("Endpoint-only comparator")
        key = method
    elif method in ("source", "joint10"):
        key = method
    else:
        key = f"{method}/{k}" if k else "source"
    return bacc(raw, d, seed, key)


def metric(raw, method, name, k, s):
    if k not in METRICS[name][2] or (method in ENDPOINT and (k != 5 or name == "bwt")):
        return None
    if name == "ten" or name == "retention":
        return st.mean(score(raw, method, k, d, s) for d in (TASKS if name == "ten" else SOURCE))
    if name == "plasticity":
        return score(raw, method, k, ARRIVAL[k-1], s)
    if name == "fwt":
        return st.mean(score(raw, method, k, d, s) - bacc(raw, d, s, "source") for d in ARRIVAL[k:])
    if name == "bwt":
        return st.mean(score(raw, method, k, d, s) - score(raw, method, j+1, d, s)
                       for j, d in enumerate(ARRIVAL[:k-1]))
    raise ValueError(name)
