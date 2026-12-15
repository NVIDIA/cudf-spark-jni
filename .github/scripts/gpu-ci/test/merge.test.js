// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {POLL_DELAYS_MS, resolveMerge} = require('../merge.js');

const REPO = {owner: 'NVIDIA', repo: 'cudf-spark-jni'};
const HEAD = 'a'.repeat(40);
const BASE = 'b'.repeat(40);
const BASE2 = 'c'.repeat(40);
const MERGE = 'd'.repeat(40);

function makeCore() {
  const outputs = {};
  return {
    outputs,
    core: {
      setOutput(k, v) { outputs[k] = v; },
      getInput() { return 'token'; },
    },
  };
}

function extractWorkerVerifyScript() {
  const workflow = fs.readFileSync(
    path.resolve(__dirname, '../../../workflows/gpu-ci-worker.yml'),
    'utf8',
  );
  const marker = '- name: Verify workload source and target';
  const start = workflow.indexOf(marker);
  assert.notEqual(start, -1, 'worker verification step not found');
  const scriptStart = workflow.indexOf('script: |\n', start);
  assert.notEqual(scriptStart, -1, 'worker script block not found');
  const lines = workflow.slice(scriptStart + 'script: |\n'.length).split('\n');
  const body = [];
  let indent = null;
  for (const line of lines) {
    if (line.trim() === '') {
      body.push('');
      continue;
    }
    const leading = line.match(/^ */)[0].length;
    if (indent === null) indent = leading;
    if (leading < indent) break;
    body.push(line.slice(indent));
  }
  return new Function('context', 'core', 'getOctokit', `return (async () => {\n${body.join('\n')}\n})();`);
}

const runWorkerVerify = extractWorkerVerifyScript();

test('resolveMerge: succeeds immediately when merge commit parents match [base, head]', async () => {
  const {core, outputs} = makeCore();
  const delays = [];
  const github = {rest: {
    pulls: {get: async () => ({data: {state: 'open', head: {sha: HEAD}, base: {ref: 'release/26.12', sha: BASE}, mergeable: true, merge_commit_sha: MERGE}})},
    git: {getCommit: async () => ({data: {sha: MERGE, parents: [{sha: BASE}, {sha: HEAD}]}})},
  }};
  const res = await resolveMerge({
    github, context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
    core, baseBranch: 'release/26.12', sleep: async ms => delays.push(ms),
  });
  assert.deepEqual(res, {mergeSha: MERGE, baseSha: BASE});
  assert.deepEqual(outputs, {'merge-sha': MERGE, 'base-sha': BASE});
  assert.deepEqual(delays, []);
});

test('resolveMerge: retries pending mergeable and transient getCommit 404 across bounded 4-attempt budget', async () => {
  const {core, outputs} = makeCore();
  const delays = [];
  let prCalls = 0;
  let commitCalls = 0;
  const github = {rest: {
    pulls: {get: async () => ({data: {
      state: 'open', head: {sha: HEAD}, base: {ref: 'main', sha: BASE},
      mergeable: ++prCalls === 1 ? null : true, merge_commit_sha: prCalls === 1 ? null : MERGE,
    }})},
    git: {getCommit: async () => {
      if (++commitCalls === 1) throw Object.assign(new Error('Not Found'), {status: 404});
      return {data: {sha: MERGE, parents: [{sha: BASE}, {sha: HEAD}]}};
    }},
  }};
  await resolveMerge({
    github, context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
    core, baseBranch: 'main', sleep: async ms => delays.push(ms),
  });
  assert.equal(prCalls, 3);
  assert.equal(commitCalls, 2);
  assert.deepEqual(delays, [2000, 5000]);
  assert.deepEqual(outputs, {'merge-sha': MERGE, 'base-sha': BASE});
});

test('resolveMerge: corroborates stale pr.base.sha or updated base branch via compareCommitsWithBasehead', async () => {
  for (const status of ['identical', 'ahead']) {
    const {core, outputs} = makeCore();
    let seenBasehead;
    const github = {rest: {
      pulls: {get: async () => ({data: {state: 'open', head: {sha: HEAD}, base: {ref: 'release/26.12', sha: BASE}, mergeable: true, merge_commit_sha: MERGE}})},
      git: {getCommit: async () => ({data: {sha: MERGE, parents: [{sha: BASE2}, {sha: HEAD}]}})},
      repos: {compareCommitsWithBasehead: async ({basehead}) => {
        seenBasehead = basehead;
        return {data: {status, merge_base_commit: {sha: BASE2}}};
      }},
    }};
    await resolveMerge({
      github, context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
      core, baseBranch: 'release/26.12', sleep: async () => {},
    });
    assert.equal(seenBasehead, `${BASE2}...refs/heads/release/26.12`);
    assert.deepEqual(outputs, {'merge-sha': MERGE, 'base-sha': BASE2});
  }
});

test('resolveMerge: fails fast on merge conflicts, non-404 errors, and identity mismatches', async () => {
  for (const [label, pr, pattern] of [
    ['merge conflict', {state: 'open', head: {sha: HEAD}, base: {ref: 'main', sha: BASE}, mergeable: false}, /merge conflicts/],
    ['closed PR', {state: 'closed', head: {sha: HEAD}, base: {ref: 'main', sha: BASE}, mergeable: true}, /head or target changed/],
    ['retargeted PR', {state: 'open', head: {sha: HEAD}, base: {ref: 'release/26.12', sha: BASE}, mergeable: true}, /head or target changed/],
    ['missing head', {state: 'open', base: {ref: 'main', sha: BASE}, mergeable: true}, /head or target changed/],
    ['invalid base sha', {state: 'open', head: {sha: HEAD}, base: {ref: 'main', sha: 'short'}, mergeable: true}, /Invalid PR base SHA/],
  ]) {
    let calls = 0;
    const {core, outputs} = makeCore();
    await assert.rejects(resolveMerge({
      github: {rest: {pulls: {get: async () => { calls++; return {data: pr}; }}}},
      context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
      core, baseBranch: 'main', sleep: async () => {},
    }), pattern, label);
    assert.equal(calls, 1, `${label} should fail on first attempt`);
    assert.deepEqual(outputs, {});
  }

  let errCalls = 0;
  const {core} = makeCore();
  await assert.rejects(resolveMerge({
    github: {rest: {
      pulls: {get: async () => ({data: {state: 'open', head: {sha: HEAD}, base: {ref: 'main', sha: BASE}, mergeable: true, merge_commit_sha: MERGE}})},
      git: {getCommit: async () => { errCalls++; throw Object.assign(new Error('Service Unavailable'), {status: 503}); }},
    }},
    context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
    core, baseBranch: 'main', sleep: async () => {},
  }), /Service Unavailable/);
  assert.equal(errCalls, 1);
});

test('resolveMerge: rejects swapped parents, non-ancestor base, and exhausted 404 after 4 attempts', async () => {
  for (const [label, github] of [
    ['swapped parents', {rest: {
      pulls: {get: async () => ({data: {state: 'open', head: {sha: HEAD}, base: {ref: 'main', sha: BASE}, mergeable: true, merge_commit_sha: MERGE}})},
      git: {getCommit: async () => ({data: {sha: MERGE, parents: [{sha: HEAD}, {sha: BASE}]}})},
    }}],
    ['non-ancestor first parent', {rest: {
      pulls: {get: async () => ({data: {state: 'open', head: {sha: HEAD}, base: {ref: 'main', sha: BASE}, mergeable: true, merge_commit_sha: MERGE}})},
      git: {getCommit: async () => ({data: {sha: MERGE, parents: [{sha: BASE2}, {sha: HEAD}]}})},
      repos: {compareCommitsWithBasehead: async () => ({data: {status: 'diverged', merge_base_commit: {sha: 'e'.repeat(40)}}})},
    }}],
    ['exhausted 404', {rest: {
      pulls: {get: async () => ({data: {state: 'open', head: {sha: HEAD}, base: {ref: 'main', sha: BASE}, mergeable: true, merge_commit_sha: MERGE}})},
      git: {getCommit: async () => { throw Object.assign(new Error('Not Found'), {status: 404}); }},
    }}],
  ]) {
    const {core, outputs} = makeCore();
    const delays = [];
    await assert.rejects(resolveMerge({
      github, context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
      core, baseBranch: 'main', sleep: async ms => delays.push(ms),
    }), /not ready/, label);
    assert.deepEqual(delays, POLL_DELAYS_MS.slice(1), label);
    assert.deepEqual(outputs, {});
  }
});

test('worker verification: accepts updated target base branch in test mode and preserves cache mode', async () => {
  const saved = {...process.env};
  try {
    // Test mode with base branch advanced since selection (status: ahead)
    Object.assign(process.env, {JNI_MODE: 'test', BASE_BRANCH: 'release/26.12', BASE_SHA: BASE, MERGE_SHA: MERGE});
    let baseheadSeen;
    await runWorkerVerify(
      {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
      makeCore().core,
      () => ({rest: {
        pulls: {get: async () => ({data: {state: 'open', head: {sha: HEAD}, base: {ref: 'release/26.12', sha: BASE2}}})},
        repos: {compareCommitsWithBasehead: async ({basehead}) => {
          baseheadSeen = basehead;
          return {data: {status: 'ahead', merge_base_commit: {sha: BASE}}};
        }},
        git: {getCommit: async () => ({data: {sha: MERGE, parents: [{sha: BASE}, {sha: HEAD}]}})},
      }}),
    );
    assert.equal(baseheadSeen, `${BASE}...refs/heads/release/26.12`);

    // Reject non-ancestor base and wrong parents
    await assert.rejects(runWorkerVerify(
      {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
      makeCore().core,
      () => ({rest: {
        pulls: {get: async () => ({data: {state: 'open', head: {sha: HEAD}, base: {ref: 'release/26.12', sha: BASE2}}})},
        repos: {compareCommitsWithBasehead: async () => ({data: {status: 'behind', merge_base_commit: {sha: BASE2}}})},
      }}),
    ), /not an ancestor/);

    await assert.rejects(runWorkerVerify(
      {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
      makeCore().core,
      () => ({rest: {
        pulls: {get: async () => ({data: {state: 'open', head: {sha: HEAD}, base: {ref: 'release/26.12', sha: BASE}}})},
        git: {getCommit: async () => ({data: {sha: MERGE, parents: [{sha: BASE}, {sha: 'f'.repeat(40)}]}})},
      }}),
    ), /does not match/);

    // Cache mode stays on trusted main parent verification without touching PR/merge APIs
    Object.assign(process.env, {JNI_MODE: 'cache', BASE_BRANCH: 'main', PARENT_RUN_ID: '123', BASE_SHA: '', MERGE_SHA: ''});
    await runWorkerVerify(
      {repo: REPO, ref: 'refs/heads/main', sha: BASE2},
      makeCore().core,
      () => ({rest: {
        actions: {getWorkflowRun: async () => ({data: {
          head_branch: 'main', path: '.github/workflows/gpu-cache.yml', event: 'push', head_sha: BASE,
        }})},
        repos: {compareCommitsWithBasehead: async () => ({data: {status: 'ahead', merge_base_commit: {sha: BASE}}})},
      }}),
    );
  } finally {
    for (const k of ['JNI_MODE', 'BASE_BRANCH', 'BASE_SHA', 'MERGE_SHA', 'PARENT_RUN_ID']) {
      if (saved[k] === undefined) delete process.env[k];
      else process.env[k] = saved[k];
    }
  }
});
