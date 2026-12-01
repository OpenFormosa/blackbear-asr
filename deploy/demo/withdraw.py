#!/usr/bin/env python3
"""Withdraw one correction from the private dataset for good, and prove it is gone.

    python deploy/demo/withdraw.py 5842-C55B                        # only lists what would be deleted
    python deploy/demo/withdraw.py 5842-C55B --yes                  # deletes, then checks
    python deploy/demo/withdraw.py 5842-C55B --recheck 1b0a3d8b... --path data/2026-12/5842-C55B.json --path ...
                                                                    # checks the old revision again later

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

The Hub's download servers can keep a copy of a file that was downloaded recently for a while after the stored
object is gone. So the script never downloads anything before it deletes, and it waits --settle seconds after
deleting before its first download: the deletion can take more than a minute to reach the storage (on 12/1 most
took effect at once, one had not after 60 s), and a download in that time puts a fresh copy in the cache. When the
only thing left is the old revision still handing out content, it reports WAIT (exit 3) and prints the --recheck
command to run later.
Exit codes: 0 PASS, 1 FAIL, 2 bad input, 3 WAIT. Reply to the visitor only after PASS.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from urllib.parse import urlsplit

from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url
from huggingface_hub.utils import build_hf_headers, get_session

REPO = 'OpenFormosa/blackbear-asr-feedback'


def probe(api: HfApi, repo: str, path: str, revision: str) -> tuple[bytes | None, str]:
    """Download the file as the Hub hands it out at that revision: (content or None, where it came from).

    Only the content counts. The Hub keeps answering a HEAD request with the old size and hash after the content is
    gone. Nothing is written to disk. Call this only after deleting: a download can leave a cached copy behind."""
    s = get_session()
    redirects = {'allow_redirects': True} if type(s).__module__.startswith('requests') else {'follow_redirects': True}
    r = s.get(hf_hub_url(repo, path, revision=revision, repo_type='dataset', endpoint=api.endpoint),
              headers=build_hf_headers(token=api.token), **redirects)
    via = f'{r.status_code} from {urlsplit(str(r.url)).hostname}'
    for h in ('x-cache', 'age'):
        if r.headers.get(h):
            via += f', {h}: {r.headers[h]}'
    return (r.content if r.status_code == 200 and r.content else None), via


def fetch(api: HfApi, repo: str, path: str, revision: str) -> bytes | None:
    return probe(api, repo, path, revision)[0]


def check_old_revision(api: HfApi, repo: str, paths: list[str], before: str) -> list[str]:
    still = []
    for p in paths:
        content, via = probe(api, repo, p, before)
        print(f'  {p} at {before[:8]}: {"still served" if content else "not served"} ({via})')
        if content:
            still.append(p)
    return still


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('code', help='the code the visitor sent, like 5842-C55B')
    ap.add_argument('--repo', default=REPO)
    ap.add_argument('--yes', action='store_true', help='really delete (default: only list)')
    ap.add_argument('--settle', type=int, default=300, metavar='SECONDS',
                    help='wait this long after deleting before the first download check (default 300)')
    ap.add_argument('--recheck', metavar='REVISION', help='only check that the old revision a withdrawal printed no '
                                                          'longer hands out the files')
    ap.add_argument('--path', action='append', default=[], metavar='PATH',
                    help='with --recheck: a file to check, as the WAIT message prints them. Needed once the Hub no '
                         'longer lists the old revision, which it may still serve files for')
    a = ap.parse_args()
    code = a.code.strip().upper()
    if not re.fullmatch(r'[0-9A-F]{4}-[0-9A-F]{4}', code):
        print(f'not a correction code: {a.code!r} (expected four hex digits, a dash, four hex digits)'); return 2
    api, kw = HfApi(), {'repo_type': 'dataset'}
    mine = re.compile(rf'/{re.escape(code)}\.(json|wav)$')

    if a.recheck:
        paths = a.path
        if not paths:
            try:
                paths = [p for p in api.list_repo_files(a.repo, revision=a.recheck, **kw) if mine.search(p)]
            except Exception as e:      # the Hub dropped the old commit, yet its files can still be served
                print(f'{code}: the Hub no longer lists revision {a.recheck[:8]} ({type(e).__name__}), but it may '
                      f'still serve its files; pass them with --path, as the WAIT message printed them'); return 2
        if not paths:
            print(f'{code}: not in revision {a.recheck[:8]}, so there is nothing to check'); return 2
        if check_old_revision(api, a.repo, paths, a.recheck):
            print(f'WAIT: still served at {a.recheck[:8]}; check again later'); return 3
        print(f'PASS: the old revision {a.recheck[:8]} serves none of {code}\'s files.'); return 0

    paths = [p for p in api.list_repo_files(a.repo, **kw) if mine.search(p)]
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
    print(f'old revision: {before}')
    for p in paths:     # control: we can see the files at the old revision (metadata only, so no copy gets cached)
        get_hf_file_metadata(hf_hub_url(a.repo, p, revision=before, **kw))
    api.delete_files(a.repo, delete_patterns=paths, commit_message=f'Withdraw {code}', **kw)
    if stored:
        api.permanently_delete_lfs_files(a.repo, stored, rewrite_history=True, **kw)
    api.super_squash_history(a.repo, commit_message='Squash history after a withdrawal', **kw)
    print(f'deleted; waiting {a.settle} s before checking the old revision')
    time.sleep(a.settle)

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
    still = check_old_revision(api, a.repo, paths, before)
    if problems:
        print('FAIL: ' + '; '.join(problems)); return 1
    if still:
        print(f'WAIT: deleted from storage and history, but the old revision still hands out {", ".join(still)}, '
              f'probably from a download cache. Check again in 30 minutes:\n'
              f'  python deploy/demo/withdraw.py {code} --recheck {before} ' + ' '.join(f'--path {p}' for p in paths))
        return 3
    print(f'PASS: {code} withdrawn. {len(commits)} commit(s) left; the old revision {before[:8]} serves none of its files.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
