#!/usr/bin/env python3
"""Withdraw one correction from the private dataset for good, and prove it is gone.

    python deploy/demo/withdraw.py 5842-C55B            # only lists what would be deleted
    python deploy/demo/withdraw.py 5842-C55B --yes      # deletes, then checks

It uses the Hugging Face login of the computer it runs on, which needs write access to the dataset.

Deleting a file from a Hub repo is not enough: older commits still hold it. So this script
  1. deletes the record (.json) and its recording (.wav) in one commit,
  2. permanently deletes their stored LFS objects, rewriting the history that points to them,
  3. squashes the git history,
  4. checks that the files are gone from the current files, from every remaining commit and from the stored objects,
     and that the revision from before the withdrawal no longer hands out their content.
Step 2 is what makes old commit ids useless. It only works for LFS objects, which is why the dataset stores every
record in LFS (feedback_store.py). A file kept as a regular git file is still served by its old commit id until the
Hub's garbage collection runs; the script deletes it anyway and reports FAIL.
It exits with 1 if any check fails.
"""
from __future__ import annotations

import argparse
import re
import sys

from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import build_hf_headers, get_session

REPO = 'OpenFormosa/blackbear-asr-feedback'


def fetch(api: HfApi, repo: str, path: str, revision: str) -> bytes | None:
    """The file's content as the Hub hands it out at that revision, or None. Only the content counts: the Hub keeps
    answering a HEAD request with the old size and hash after the content itself is gone. Nothing is written to disk."""
    s = get_session()
    redirects = {'allow_redirects': True} if type(s).__module__.startswith('requests') else {'follow_redirects': True}
    r = s.get(hf_hub_url(repo, path, revision=revision, repo_type='dataset', endpoint=api.endpoint),
              headers=build_hf_headers(token=api.token), **redirects)
    return r.content if r.status_code == 200 and r.content else None


def served(api: HfApi, repo: str, path: str, revision: str) -> bool:
    return fetch(api, repo, path, revision) is not None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('code', help='the code the visitor sent, like 5842-C55B')
    ap.add_argument('--repo', default=REPO)
    ap.add_argument('--yes', action='store_true', help='really delete (default: only list)')
    a = ap.parse_args()
    code = a.code.strip().upper()
    if not re.fullmatch(r'[0-9A-F]{4}-[0-9A-F]{4}', code):
        print(f'not a correction code: {a.code!r} (expected four hex digits, a dash, four hex digits)'); return 2

    api, kw = HfApi(), {'repo_type': 'dataset'}
    paths = [p for p in api.list_repo_files(a.repo, **kw) if re.search(rf'/{re.escape(code)}\.(json|wav)$', p)]
    if not paths:
        print(f'{code}: nothing in {a.repo}'); return 1
    stored = [f for f in api.list_lfs_files(a.repo, **kw) if f.filename in paths]
    not_lfs = sorted(set(paths) - {f.filename for f in stored})
    print(f'{code}: {", ".join(paths)}; stored as LFS: {len(stored)} of {len(paths)}')
    if not_lfs:
        print(f'warning: {", ".join(not_lfs)} is a regular git file; old commit ids will still serve it after this')
    if not a.yes:
        print('dry run: add --yes to delete'); return 0

    before = api.list_repo_commits(a.repo, **kw)[0].commit_id
    for p in paths:                         # control: the check below must see the files before we delete them
        if not served(api, a.repo, p, before):
            print(f'cannot read {p} at {before[:8]} before deleting, so the check would prove nothing; nothing deleted')
            return 1
    api.delete_files(a.repo, delete_patterns=paths, commit_message=f'Withdraw {code}', **kw)
    if stored:
        api.permanently_delete_lfs_files(a.repo, stored, rewrite_history=True, **kw)
    api.super_squash_history(a.repo, commit_message='Squash history after a withdrawal', **kw)

    problems = [f'{p} was a regular git file, not an LFS object' for p in not_lfs]
    if set(paths) & set(api.list_repo_files(a.repo, **kw)):
        problems.append('still in the current files')
    commits = api.list_repo_commits(a.repo, **kw)
    for c in commits:
        if set(paths) & set(api.list_repo_files(a.repo, revision=c.commit_id, **kw)):
            problems.append(f'still in commit {c.commit_id[:8]}')
    oids = {f.file_oid for f in stored}
    if any(f.file_oid in oids for f in api.list_lfs_files(a.repo, **kw)):
        problems.append('a stored object is still listed')
    for p in paths:
        if served(api, a.repo, p, before):
            problems.append(f'{p} still served at the old revision {before[:8]}')
    if problems:
        print('FAIL: ' + '; '.join(problems)); return 1
    print(f'PASS: {code} withdrawn. {len(commits)} commit(s) left; the old revision {before[:8]} serves none of its files.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
