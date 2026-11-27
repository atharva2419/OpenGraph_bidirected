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

where the two channels use a **clean, unambiguous directed normalization**:

```
A_out = D_out^-1/2 · A · D_in^-1/2      (row i aggregates from i's out-neighbors)
A_in  = A_out^T = D_in^-1/2 · A^T · D_out^-1/2   (row i aggregates from i's in-neighbors)
```

- New helpers: `directed_normalize_adj()` and `make_directed_torch_adj()`
- New accessor: `get_model_adj()` returns `(A_out, A_in)` in directed mode, or a single adjacency otherwise
- The two channels are **exact transposes**, so their direction semantics are well defined (earlier drafts reused the undirected `normalize_adj`, which transposes internally and used a single degree vector on both sides — that quietly swapped/mismatched the channels)
- Bipartite / rectangular matrices still use the original OpenGraph path unchanged

### 2. Directed graph tokenizer (`model.py` → `TopoEncoder`)

Each GNN smoothing step aggregates both directions:

```
h^(l+1) = fuse( A_out · h^(l) , A_in · h^(l) )
```

The fusion is configurable (see `--dir_fusion` below). Layer outputs are still summed across depths as in the original design. The rest of the stack (initial projector, graph transformer, losses) is unchanged unless noted below.

> **Note on the frozen tokenizer.** OpenGraph runs the `TopoEncoder` inside `torch.no_grad()` — the tokenizer is a *frozen* feature extractor (its only parameter is a non-affine `LayerNorm`). Fusion is therefore a **fixed hyperparameter**, not a learned one. True learnable fusion (per-node/per-layer `α`, or a concat→linear projection) requires un-freezing the tokenizer, which is a larger change — see *Planned extensions*.

### 3. New flags

| Argument | Default | Description |
|----------|---------|-------------|
| `--directed_mode` | `0` | `1` = use `(A_out, A_in)`; `0` = original behavior |
| `--dir_fusion` | `sum` | how to combine channels: `sum` (`A_out h + A_in h`), `mean`, or `alpha` |
| `--dir_alpha` | `0.5` | weight on the outgoing channel when `--dir_fusion alpha` (incoming gets `1-alpha`) |

Added in both `node_classification/params.py` and `link_prediction/params.py`.

### 4. Training / inference wiring

- `main.py` in both tasks calls `handler.get_model_adj()` instead of reading `torch_adj` directly
- In directed mode, training uses **direction-aware edge masking** (`Masker.mask_directed`). The target edges of each batch are removed from the graph the tokenizer sees, so the model cannot read the answer off the input; the remaining graph is then renormalized as `A_out = D_out^-1/2 A D_in^-1/2`, `A_in = A_out^T`
  - Link prediction (`cal_loss`): only `u→v` is hidden; a reverse edge `v→u` stays visible, since it is a separate fact
  - Node classification (`cal_loss_node`): node↔class-node links are undirected by construction, so both directions are hidden
  - `--mask_method none` disables masking (this reproduces the earlier, leaky behaviour); `--mask_method random` drops random edges before renormalizing
  - Evaluation never masks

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

### Preparing directed datasets (Cornell / Wisconsin / Texas)

The bundled `cora` / `citeseer` / `pubmed` pickles are **symmetrized**, so they carry
no directional signal. Use the WebKB datasets, which are genuinely directed and
heterophilous. A helper script downloads them (from the canonical geom-gcn release)
and writes them in OpenGraph's pickle format with the directed graph block preserved
and class nodes appended:

```bash
cd node_classification
python prepare_webkb.py                    # cornell, wisconsin, texas (split 0)
python prepare_webkb.py --split 3          # use a different geom-gcn split (0..9)
```

This creates `datasets/<name>/{adj_-1.pkl, label.pkl, mask_-1.pkl}`.

> **Note:** `node_classification/main.py` performs **zero-shot inference only** (no
> training loop) — it requires a pre-trained checkpoint via `--load_model`. Train in
> `link_prediction/` if you want a directed-pretrained model.

### Node classification (directed mode)

From the repo root:

```bash
cd node_classification
python main.py --load_model pretrn_gen1 --tstdata <dataset_name> --directed_mode 1 --epoch 0
```

Example directed datasets (after running `prepare_webkb.py`):

```bash
python main.py --load_model pretrn_gen1 --tstdata cornell  --directed_mode 1 --epoch 0
python main.py --load_model pretrn_gen1 --tstdata wisconsin --directed_mode 1 --epoch 0

# sweep the out/in balance
python main.py --load_model pretrn_gen1 --tstdata cornell --directed_mode 1 --dir_fusion alpha --dir_alpha 0.7 --epoch 0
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

- Learnable fusion: `h' = α ⊙ (A_out h) + (1-α) ⊙ (A_in h)` with per-node or per-layer `α`, or a `concat → linear` projection. **Requires un-freezing the `TopoEncoder`** (remove the `torch.no_grad()` around it in `cal_loss*`) so the fusion parameters receive gradients; the current fixed-`α` knob (`--dir_fusion alpha`) is the frozen-tokenizer-compatible version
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
