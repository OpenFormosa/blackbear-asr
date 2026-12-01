#!/usr/bin/env python3
"""Withdraw one correction from the private dataset for good, and prove it is gone.

    python deploy/demo/withdraw.py 5842-C55B            # only lists what would be deleted
    python deploy/demo/withdraw.py 5842-C55B --yes      # deletes, then checks

It uses the Hugging Face login of the computer it runs on, which needs write access to the dataset.

Deleting a file from a Hub repo is not enough: older commits still hold the record's text, and the recording's
stored object can still be served by its old revision. So this script
  1. deletes the record (.json) and its recording (.wav) in one commit,
  2. permanently deletes the recording's stored object, rewriting the history that points to it,
  3. squashes the git history, so no older commit holds the record's text,
  4. checks that the files are gone from the current files, from every remaining commit and from the stored
     objects, and that the revision from before the withdrawal can no longer serve them.
It exits with 1 if any check fails.
"""
from __future__ import annotations

import argparse
import re
import sys

from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

REPO = 'OpenFormosa/blackbear-asr-feedback'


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
    print(f'{code}: {", ".join(paths)}; stored objects: {len(stored)}')
    if not a.yes:
        print('dry run: add --yes to delete'); return 0

    before = api.list_repo_commits(a.repo, **kw)[0].commit_id
    for p in paths:                         # control: the check below can see these files before we delete them
        get_hf_file_metadata(hf_hub_url(a.repo, p, revision=before, **kw))
    api.delete_files(a.repo, delete_patterns=paths, commit_message=f'Withdraw {code}', **kw)
    if stored:
        api.permanently_delete_lfs_files(a.repo, stored, rewrite_history=True, **kw)
    api.super_squash_history(a.repo, commit_message='Squash history after a withdrawal', **kw)

    problems = []
    if any(p.endswith('.wav') for p in paths) and not stored:
        problems.append('the recording was not among the stored objects, so its permanent deletion is not proven')
    if set(paths) & set(api.list_repo_files(a.repo, **kw)):
        problems.append('still in the current files')
    commits = api.list_repo_commits(a.repo, **kw)
    for c in commits:
        if set(paths) & set(api.list_repo_files(a.repo, revision=c.commit_id, **kw)):
            problems.append(f'still in commit {c.commit_id[:8]}')
    oids = {f.file_oid for f in stored}
    if any(f.file_oid in oids for f in api.list_lfs_files(a.repo, **kw)):
        problems.append('recording object still stored')
    for p in paths:
        try:
            get_hf_file_metadata(hf_hub_url(a.repo, p, revision=before, **kw))
            problems.append(f'{p} still served at the old revision {before[:8]}')
        except Exception:
            pass                                    # 404 for the revision or the file: what we want
    if problems:
        print('FAIL: ' + '; '.join(problems)); return 1
    print(f'PASS: {code} withdrawn. {len(commits)} commit(s) left; the old revision {before[:8]} serves neither file.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
