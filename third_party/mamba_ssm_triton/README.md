Vendored on 2026-11-20: `mamba_ssm/ops/triton`, `mamba_ssm/utils/{torch,determinism}.py` of mamba-ssm 2.3.2.post1, unmodified
(the version pinned by `artifacts/barbet/requirements-inference.txt`).  `mamba_ssm/__init__.py` is replaced by a stub.
On the path through `.venv/lib/python3.12/site-packages/mamba_ssm_triton.pth`.  Without it Barbet falls back to a per-position
Python scan that keeps one full state (3072 x 64 values) per token for the backward pass: S2/S3 ran out of 80 GB at any batch size.
