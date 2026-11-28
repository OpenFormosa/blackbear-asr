# Pure-Python (Triton) subset of mamba-ssm 2.3.2.post1 (Apache-2.0, see ../LICENSE), sha256 of the sdist
# 104cc47e9101e5401a675fa2b784f2952b9b037f3b1dd83b5ac544394e95d028.  Only ops/triton and the two utils they import are vendored:
# Barbet (modeling_barbet.py) needs mamba_chunk_scan_combined and the gated RMSNorm; the upstream __init__ also imports the
# compiled selective_scan_cuda extension (Mamba-1), which cannot be built here (no CUDA compiler on this cluster).
__version__ = "2.3.2.post1"
