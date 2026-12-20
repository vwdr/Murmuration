"""Matched survey RL without any demonstrations."""
from pathlib import Path
import torch
from learn import Actor, improve, save
from survey import Coverage

if __name__ == '__main__':
    Path('runs').mkdir(exist_ok=True)
    for seed in (11,22,33):
        torch.manual_seed(seed)
        actor = Actor()
        torch.manual_seed(100+seed)
        print('Cold survey',seed,flush=True)
        improve(actor,seed,30,bonus=Coverage)
        save(actor,'scratch'+str(seed))
