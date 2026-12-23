"""
Fair baseline runners: Proposed_v2와 동일한 12차원 입력 사용
(is_pre, is_post, run_len_norm, pos_in_run, is_long_holiday, is_weekend_hol 추가)
"""
import copy
from hofel.config import Config
from hofel.runners.run_fedavg import run_fedavg
from hofel.runners.run_fedprox import run_fedprox
from hofel.runners.run_fedper import run_fedper
from hofel.runners.run_ditto import run_ditto
from hofel.runners.run_local import run_local
from hofel.runners.run_centralized import run_centralized


def _fair_config(config):
    cfg = copy.deepcopy(config)
    cfg.use_expanded_feats = True
    cfg.input_dim = 12   # 6 base + is_pre + is_post + run_len + pos + is_long + is_weekend_hol
    return cfg


def run_fedavg_fair(config=None):
    return run_fedavg(_fair_config(config or Config()))

def run_fedprox_fair(config=None):
    return run_fedprox(_fair_config(config or Config()))

def run_fedper_fair(config=None):
    return run_fedper(_fair_config(config or Config()))

def run_ditto_fair(config=None):
    return run_ditto(_fair_config(config or Config()))

def run_local_fair(config=None):
    return run_local(_fair_config(config or Config()))

def run_centralized_fair(config=None):
    return run_centralized(_fair_config(config or Config()))
