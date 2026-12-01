"""Where corrections go: a private Hugging Face dataset that keeps every record as an LFS object.

Why LFS: a withdrawal must remove a record for good. The Hub can permanently delete an LFS object. After that, every
old commit that pointed to it serves nothing (403). A regular git file cannot be deleted this way. Once its commit is
squashed away, the Hub still serves the file by the old commit id until its garbage collection runs, and we cannot
start that. We tested both on 12/1.

So the dataset's .gitattributes sends everything under data/ to LFS (GITATTRIBUTES_RULE), and commit() checks how the
Hub will store each file before it uploads anything. If a record would become a regular git file, nothing is uploaded
and NotStoredAsLFS is raised; the server keeps the corrections in memory and tries again later.

Only huggingface_hub is needed, so withdraw.py and the round-trip test can use this on any computer.
"""
from __future__ import annotations

import io
import logging

GITATTRIBUTES_RULE = 'data/** filter=lfs diff=lfs merge=lfs -text'


class NotStoredAsLFS(RuntimeError):
    """The Hub would keep a correction as a regular git file, which a withdrawal cannot fully delete."""


def commit(repo: str, token: str | None, files: list[tuple[str, bytes]], message: str):
    """Commit (path, content) pairs to the dataset in one commit, only if the Hub stores every one of them in LFS.

    Records (.json) are checked first, then recordings. The check uploads nothing that would be kept as a regular
    file: the Hub only sees the first 512 bytes of each file, which it needs to decide. Every file is handed over as a
    BytesIO, so huggingface_hub uploads over plain HTTP and keeps no Xet cache on the local disk.
    """
    from huggingface_hub import CommitOperationAdd, HfApi
    logging.getLogger('huggingface_hub').setLevel(logging.ERROR)   # it warns that BytesIO skips Xet: that is the point
    api, kw = HfApi(token=token), {'repo_id': repo, 'repo_type': 'dataset'}
    ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=io.BytesIO(d)) for p, d in files]
    records = [op for op in ops if op.path_in_repo.endswith('.json')]
    others = [op for op in ops if not op.path_in_repo.endswith('.json')]
    for group in (records, others):
        if not group:
            continue
        api.preupload_lfs_files(additions=group, free_memory=False, **kw)   # asks the Hub, uploads only LFS files
        regular = [op.path_in_repo for op in group if op._upload_mode != 'lfs']
        if regular:
            raise NotStoredAsLFS(f'{len(regular)} file(s) would be regular git files; '
                                 f'add "{GITATTRIBUTES_RULE}" to the dataset .gitattributes')
    return api.create_commit(operations=ops, commit_message=message, **kw)
