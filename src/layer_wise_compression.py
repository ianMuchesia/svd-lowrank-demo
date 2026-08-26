import time
import json
from typing import Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.transformer_extraction import create_svd_linear,extract_layers,replace_module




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
    
  
    
            
    modules_list = list(model.named_modules())
  
    for name, module in modules_list:
       
        if name.endswith("mlp.c_fc"):
            
            layer_idx = int(name.split(".")[2])
            
            
            
            rank = layer_ranks.get(layer_idx)
            
            if rank is None:
                continue
            svd_layer = create_svd_linear(module,rank,device)
            replace_module(model,name,svd_layer)
            
            print(f"Layer {layer_idx}:rank {rank}")
            
        
            
            
            
    return model



def get_layer_shapes_and_ranks(layer_ranks: dict, weight_shape=(3072, 768)) -> list:
    # weight_shape here should match your actual c_fc weight shape (m, n)
    return [(weight_shape[0], weight_shape[1], k) for k in layer_ranks.values() if k is not None]