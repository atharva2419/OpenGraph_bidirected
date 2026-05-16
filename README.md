# OpenGraph (Directed Extension)

Research fork of [OpenGraph](https://github.com/HKUDS/OpenGraph) that adds **explicit directed-graph support** to the graph tokenizer and topology encoder. The upstream model treats square adjacency matrices as a single (effectively undirected) structure; this repository separates **outgoing** and **incoming** neighborhoods so direction is preserved during message passing.

**Upstream project:** [HKUDS/OpenGraph](https://github.com/HKUDS/OpenGraph)  
**Paper:** [OpenGraph: Towards Open Graph Foundation Models](https://arxiv.org/abs/2403.01121) (Xia, Kao, Huang; EMNLP 2024)

This codebase is **not** affiliated with the original authors. It is maintained for directed (and future signed/directed) graph learning experiments—for example, node classification on directed citation/web graphs such as Cornell and Wisconsin, compared against directed GNN baselines.

---

## What changed

### 1. Data pipeline (`data_handler.py`)

When `--directed_mode 1` is set on a **square** adjacency matrix:

| Symbol | Meaning |
|--------|---------|
| `A_out` | Normalized adjacency of original directed edges |
| `A_in` | Normalized adjacency of `A^T` (incoming edges) |

- New helper: `make_directed_torch_adj()`
- New accessor: `get_model_adj()` returns `(A_out, A_in)` in directed mode, or a single adjacency otherwise
- Bipartite / rectangular matrices still use the original OpenGraph path unchanged

### 2. Directed graph tokenizer (`model.py` → `TopoEncoder`)

Each GNN smoothing step aggregates both directions:

```
h^(l+1) = A_out · h^(l) + A_in · h^(l)
```

Layer outputs are still summed across depths as in the original design. The rest of the stack (initial projector, graph transformer, losses) is unchanged unless noted below.

### 3. New flag

| Argument | Default | Description |
|----------|---------|-------------|
| `--directed_mode` | `0` | `1` = use `(A_out, A_in)`; `0` = original behavior |

Added in both `node_classification/params.py` and `link_prediction/params.py`.

### 4. Training / inference wiring

- `main.py` in both tasks calls `handler.get_model_adj()` instead of reading `torch_adj` directly
- In directed mode, edge masking during loss computation is **skipped** (the existing masker assumes one adjacency matrix). Full-graph topology encoding is used for the topo encoder in that path

### 5. Backward compatibility

With `--directed_mode 0` (default), behavior matches upstream OpenGraph for undirected and bipartite graphs.

---

## Repository layout

```
.
├── node_classification/   # Zero-shot / few-shot node classification (test harness)
├── link_prediction/       # Link prediction and pre-training
├── datasets/                # Pickled adjacency, labels, masks (per dataset)
├── Models/                  # Pre-trained checkpoints (see Models/readme)
├── graph_generation/        # LLM-based synthetic graph generation (from upstream)
└── History/                 # Training logs for saved runs
```

Core files touched by the directed extension:

- `node_classification/data_handler.py`, `model.py`, `main.py`, `params.py`
- `link_prediction/data_handler.py`, `model.py`, `main.py`, `params.py`

---

## Environment

Tested with a similar stack to upstream:

- Python 3.10+
- PyTorch 1.13+
- NumPy, SciPy

Unzip dataset archives under `datasets/` as needed. Download upstream pre-trained weights from the link in `Models/readme` if you want to load official checkpoints (`--load_model`).

---

## Usage

### Node classification (directed mode)

From the repo root:

```bash
cd node_classification
python main.py --tstdata <dataset_name> --directed_mode 1
```

Example datasets with directed structure (after preparing `adj_-1.pkl`, `label.pkl`, `mask_-1.pkl` under `datasets/<name>/`):

```bash
python main.py --tstdata cornell --directed_mode 1
python main.py --tstdata wisconsin --directed_mode 1
```

Optional: load an upstream checkpoint (undirected pretrain; directed mode still applies at test time):

```bash
python main.py --load_model pretrn_gen1 --tstdata cornell --directed_mode 1 --epoch 0
```

### Link prediction (directed mode)

```bash
cd link_prediction
python main.py --tstdata <dataset_name> --directed_mode 1
```

Pre-training with directed graphs (modify `trn_datasets` / `tst_datasets` in `main.py` as needed):

```bash
python main.py --save my_directed_run --directed_mode 1
```

### Undirected / original behavior

Omit the flag or set `--directed_mode 0`.

---

## Directed vs undirected (conceptual)

```
Undirected (upstream):     h' = A · h

Directed (this fork):      h' = A_out · h + A_in · h
                           A_in = normalized(A^T)
```

For research comparisons, report both settings on the same splits so gains are attributable to explicit direction rather than other hyperparameters.

---

## Planned / suggested extensions

Not implemented here yet; natural next steps for signed or richer directed GFM work:

- Learnable fusion: `h' = α ⊙ (A_out h) + (1-α) ⊙ (A_in h)` with per-node or per-layer `α`
- Direction-aware edge masking (mask `(u,v)` without removing `(v,u)`)
- Signed directed channels: `A_out^+`, `A_in^+`, `A_out^-`, `A_in^-`
- Directed SVD / dual initial projectors for `A_out` and `A_in`

---

## Citing the original work

If you use OpenGraph ideas, data, or checkpoints, cite the **original** paper:

```bibtex
@inproceedings{xia2024opengraph,
  title={OpenGraph: Towards Open Graph Foundation Models},
  author={Xia, Lianghao and Kao, Ben and Huang, Chao},
  booktitle={EMNLP},
  year={2024}
}
```

If you use **this directed extension**, please also cite the upstream repository: https://github.com/HKUDS/OpenGraph

---

## License

This repository inherits the [LICENSE](LICENSE) from the upstream OpenGraph distribution. Directed-extension code is provided under the same terms unless you add a separate notice.
