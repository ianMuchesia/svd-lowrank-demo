import time
import json
from typing import Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader



def get_layer_ranks(strategy:str, n_layers:int=12,base_rank:int=100)->dict:
    
    ranks = {}
    
    
    if strategy == "A_uniform":
        #compress all layers equally
        for i in range(n_layers):
            ranks[i] = base_rank
            
    elif strategy == "B_dense_only":
        #Strategy B: only compresss dense (MLP c_fc) 
        for i in range(n_layers):
            ranks[i] = base_rank
            
    elif strategy == "C_early_aggressive_late_light":
        for i in range(n_layers):
            if i < n_layers // 3:
                ranks[i] = base_rank // 4
            elif i < 2 * n_layers //3:
                ranks[i] = base_rank // 2
            else:
                ranks[i] = base_rank
                
    else:
        raise ValueError(f"Unkown Strategy: {strategy}")
    
    
    
    return ranks


def inject_svd_by_strategy(model,layer_ranks:dict,device):
    
    
    for name, module in list(model.named_modules()):
        if name.endswith("mlp.c_fc"):
            
            layer_idx = int(name.split(".")[2])
            
            rank = layer_ranks.get(layer_idx)
            
            if rank is None:
                continue
            svd_layer = create_svd_linear(module,rank,device)
            replace_module(model,name,svd_layer)
            
            print(f"Layer {layer_idx}:rank {rank}")
            
            
            
    return model