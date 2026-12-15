// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use strict';

const SHA_RE = /^[0-9a-f]{40}$/;
const POLL_DELAYS_MS = [0, 2000, 5000, 10000];
const defaultSleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function resolveMerge({github, context, core, baseBranch, sleep = defaultSleep}) {
  const match = /^refs\/heads\/pull-request\/([1-9][0-9]*)$/.exec(context.ref || '');
  if (!match) throw new Error('Expected an approved copied PR');
  if (baseBranch !== 'main' && !/^release\/[0-9]{2}\.[0-9]{2}$/.test(baseBranch || '')) {
    throw new Error(`Unsupported JNI target branch: ${baseBranch}`);
  }
  const pull_number = Number(match[1]);
  for (const delay of POLL_DELAYS_MS) {
    if (delay) await sleep(delay);
    const {data: pr} = await github.rest.pulls.get({...context.repo, pull_number});
    if (pr.state !== 'open' || pr.head?.sha !== context.sha || pr.base?.ref !== baseBranch) {
      throw new Error('PR head or target changed during suite selection');
    }
    if (!SHA_RE.test(pr.base?.sha || '')) throw new Error('Invalid PR base SHA');
    if (pr.mergeable === false) {
      throw new Error(`PR #${pull_number} has merge conflicts against ${baseBranch}`);
    }
    if (pr.mergeable !== true || !SHA_RE.test(pr.merge_commit_sha || '')) continue;
    let commit;
    try {
      ({data: commit} = await github.rest.git.getCommit({
        ...context.repo, commit_sha: pr.merge_commit_sha,
      }));
    } catch (err) {
      if (err?.status === 404) continue;
      throw err;
    }
    const parents = (commit.parents || []).map(p => p.sha);
    if (commit.sha !== pr.merge_commit_sha || parents.length !== 2 || parents[1] !== context.sha) {
      continue;
    }
    let baseSha = pr.base.sha;
    if (parents[0] !== baseSha) {
      if (!SHA_RE.test(parents[0] || '')) continue;
      let lineage;
      try {
        ({data: lineage} = await github.rest.repos.compareCommitsWithBasehead({
          ...context.repo, basehead: `${parents[0]}...refs/heads/${baseBranch}`, per_page: 1,
        }));
      } catch (err) {
        if (err?.status === 404) continue;
        throw err;
      }
      if (['ahead', 'identical'].includes(lineage.status) &&
          lineage.merge_base_commit?.sha === parents[0]) {
        baseSha = parents[0];
      } else {
        continue;
      }
    }
    core.setOutput('merge-sha', pr.merge_commit_sha);
    core.setOutput('base-sha', baseSha);
    return {mergeSha: pr.merge_commit_sha, baseSha};
  }
  throw new Error(`PR #${pull_number} test merge commit is not ready; rerun CI`);
}

module.exports = {POLL_DELAYS_MS, resolveMerge};
