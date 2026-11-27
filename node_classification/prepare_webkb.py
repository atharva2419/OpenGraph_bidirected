"""Prepare directed WebKB datasets (Cornell / Wisconsin / Texas) in OpenGraph format.

Downloads the canonical geom-gcn release of the WebKB graphs and writes them in
the exact pickle layout the OpenGraph node-classification handler expects:

    datasets/<name>/adj_-1.pkl   scipy COO of shape (N + C, N + C)
                                  - top-left N x N block: the *directed* graph
                                    (edges kept as src -> dst, NOT symmetrized)
                                  - last C rows/cols: one "class node" per class,
                                    connected symmetrically to the TRAIN nodes of
                                    that class (this is how OpenGraph turns node
                                    classification into link prediction)
    datasets/<name>/label.pkl    int array of length N, values 0..C-1
    datasets/<name>/mask_-1.pkl  dict with bool arrays 'train' / 'valid' / 'test'
                                  (length N), from a standard geom-gcn split

Unlike the bundled cora/citeseer pickles (which are symmetrized), the graph block
here stays directed so that --directed_mode 1 actually has direction to exploit.

Usage:
    python prepare_webkb.py                       # cornell, wisconsin, texas; split 0
    python prepare_webkb.py --datasets cornell    # one dataset
    python prepare_webkb.py --split 3             # use geom-gcn split index 3 (0..9)
"""
import argparse
import io
import os
import pickle
import urllib.request

import numpy as np
import scipy.sparse as sp

BASE = 'https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master'


def _fetch(path):
    return urllib.request.urlopen(BASE + path, timeout=60).read()


def load_webkb(name):
    """Return (edges [E,2] int, labels [N] int) for a geom-gcn WebKB dataset."""
    feat_lines = _fetch(f'/new_data/{name}/out1_node_feature_label.txt').decode().splitlines()
    labels = {}
    for line in feat_lines[1:]:  # skip header
        node_id, _feature, label = line.split('\t')
        labels[int(node_id)] = int(label)
    n = len(labels)
    label_arr = np.array([labels[i] for i in range(n)], dtype=np.int64)

    edge_lines = _fetch(f'/new_data/{name}/out1_graph_edges.txt').decode().splitlines()
    edges = []
    for line in edge_lines[1:]:  # skip header
        src, dst = line.split('\t')
        edges.append((int(src), int(dst)))
    edges = np.array(edges, dtype=np.int64)
    return edges, label_arr


def load_split(name, split):
    """Return (train_mask, valid_mask, test_mask) bool arrays for a geom-gcn split."""
    buf = _fetch(f'/splits/{name}_split_0.6_0.2_{split}.npz')
    z = np.load(io.BytesIO(buf))
    return (z['train_mask'].astype(bool), z['val_mask'].astype(bool), z['test_mask'].astype(bool))


def build_adj(edges, labels, train_mask):
    """Build the (N+C) x (N+C) directed adjacency with appended class nodes."""
    n = labels.shape[0]
    num_classes = int(labels.max()) + 1
    total = n + num_classes

    rows, cols = [], []

    # Directed graph edges (src -> dst), kept as-is. Drop self-loops; the model
    # adds them back via --selfloop if requested.
    mask = edges[:, 0] != edges[:, 1]
    rows.extend(edges[mask, 0].tolist())
    cols.extend(edges[mask, 1].tolist())

    # Class nodes: symmetric edge between class node (n + c) and every TRAIN node
    # whose label is c. Symmetric so the class prototype both sends and receives
    # along whichever direction the topo encoder propagates.
    train_idx = np.where(train_mask)[0]
    for node in train_idx:
        c = int(labels[node])
        cnode = n + c
        rows.extend([cnode, node])
        cols.extend([node, cnode])

    data = np.ones(len(rows), dtype=np.float32)
    adj = sp.coo_matrix((data, (np.array(rows), np.array(cols))), shape=(total, total))
    # Collapse any duplicate (src, dst) pairs into a single edge.
    adj.sum_duplicates()
    adj.data[:] = 1.0
    return adj


def prepare(name, split, data_dir):
    edges, labels = load_webkb(name)
    train_mask, valid_mask, test_mask = load_split(name, split)
    n = labels.shape[0]
    assert train_mask.shape[0] == n, f'split size {train_mask.shape[0]} != node count {n}'

    adj = build_adj(edges, labels, train_mask)
    num_classes = int(labels.max()) + 1

    out_dir = os.path.join(data_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'adj_-1.pkl'), 'wb') as fs:
        pickle.dump(adj, fs)
    with open(os.path.join(out_dir, 'label.pkl'), 'wb') as fs:
        pickle.dump(labels, fs)
    with open(os.path.join(out_dir, 'mask_-1.pkl'), 'wb') as fs:
        pickle.dump({'train': train_mask, 'valid': valid_mask, 'test': test_mask}, fs)

    # Directedness sanity check on the graph block.
    g = adj.tocsr()[:n, :n]
    asym = (g != g.T).nnz
    print(f'[{name}] nodes={n} classes={num_classes} dir_edges={int(g.nnz)} '
          f'asymmetric_entries={asym} train/val/test={int(train_mask.sum())}/'
          f'{int(valid_mask.sum())}/{int(test_mask.sum())} -> {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare directed WebKB datasets for OpenGraph')
    parser.add_argument('--datasets', nargs='+', default=['cornell', 'wisconsin', 'texas'])
    parser.add_argument('--split', type=int, default=0, help='geom-gcn split index (0..9)')
    parser.add_argument('--data_dir', default='../datasets', type=str)
    args = parser.parse_args()
    for name in args.datasets:
        prepare(name, args.split, args.data_dir)
