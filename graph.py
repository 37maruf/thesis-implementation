"""
District adjacency graph used by the ST-GNN's FiLM-GAT layers.

Loads graph.pkl (DIST_IDX, ADJACENCY, edge_index_np, edge_index_ext_np)
exported by CELL 12 of the training script — the exact same base-adjacency
and 2-hop-extended edge lists used during training. Nothing is rebuilt
from scratch here.
"""
import pickle

import torch

from . import config as cfg


def load_graph():
    with open(cfg.GRAPH_PATH, 'rb') as f:
        return pickle.load(f)


_GRAPH = load_graph()

DIST_IDX = _GRAPH['DIST_IDX']
ADJACENCY = _GRAPH['ADJACENCY']
EDGE_INDEX_NP = _GRAPH['edge_index_np']
EDGE_INDEX_EXT_NP = _GRAPH['edge_index_ext_np']


def get_edge_tensors(device):
    """Returns (edge_index, edge_index_ext) as torch.long tensors on device,
    matching EDGE_INDEX / EDGE_INDEX_EXT from CELL 3 of training."""
    edge_index = torch.tensor(EDGE_INDEX_NP, dtype=torch.long).to(device)
    edge_index_ext = torch.tensor(EDGE_INDEX_EXT_NP, dtype=torch.long).to(device)
    return edge_index, edge_index_ext
