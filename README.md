# murk-jepa

Compute-efficient underwater visual place recognition under turbidity: cross-condition JEPA vs compute-matched contrastive learning, with frozen DINOv2/AnyLoc as reference. Evaluated on [SEALOC](https://sealoc.github.io/sealoc/) (CC BY 4.0) with synthetic, physically motivated murk.

```bash
python -m venv .venv && .venv/bin/pip install -e . torch torchvision timm faiss-cpu opencv-python-headless scikit-learn fvcore pandas matplotlib pyyaml pytest
scripts/download_sealoc.sh <data_root> qdch0ftq          # PAR=4 parallel connections
PYTHONPATH=src .venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python scripts/feasibility.py --config configs/feasibility.yaml --sites qdch0ftq
```

Layout: `src/murkjepa/{data,degrade,models,eval,train}`; module contracts in `INTERFACES.md`. Data, weights and results are not tracked.
