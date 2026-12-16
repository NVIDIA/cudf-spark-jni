// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {
  POLL_DELAYS_MS,
  changedFilesFromMerge,
  hasSkipCiTitle,
  resolveMerge,
  selectMergeSuites,
  selectPullRequestSuites,
  verifyMergeCheckout,
} = require('../merge.js');

const REPO = {owner: 'NVIDIA', repo: 'cudf-spark-jni'};
const REPO_ROOT = path.resolve(__dirname, '../../../..');
const HEAD = 'a'.repeat(40);
const BASE = 'b'.repeat(40);
const BASE2 = 'c'.repeat(40);
const MERGE = 'd'.repeat(40);

function makeCore() {
  const outputs = {};
  const notices = [];
  const infos = [];
  let summaryText = '';
  const summary = {
    addHeading(h) { summaryText += `${h}\n`; return summary; },
    addRaw(r) { summaryText += r; return summary; },
    async write() {},
  };
  return {
    outputs,
    notices,
    infos,
    getSummary: () => summaryText,
    core: {
      setOutput(k, v) { outputs[k] = v; },
      getInput() { return 'token'; },
      notice(m) { notices.push(m); },
      info(m) { infos.push(m); },
      summary,
    },
  };
}

// Local selectSuites mirror matching NVIDIA/spark-rapids-common/workflow-suite-selector
function localSelectSuites(files, config) {
  const {posix: {matchesGlob}} = path;
  const changed = files.flatMap(f => [f.filename, f.previous_filename].filter(Boolean));
  const matches = (file, p) => (p.endsWith('/') ? file.startsWith(p) : file === p);
  const sharedPaths = config.shared_paths || [];
  const shared = changed.some(file => sharedPaths.some(p => matches(file, p)));
  return Object.entries(config.suites).filter(([, suite]) =>
    suite.enabled !== false && (shared || changed.some(file =>
      (suite.paths === undefined || suite.paths.some(p => p === '**' || matches(file, p))) &&
      !suite.exclude_paths?.some(p => matches(file, p) ||
        matchesGlob(file, p.endsWith('/') ? `${p}**` : p))))).map(([name]) => name);
}

function prepareFixtureCatalog(relPath, disabled = []) {
  const catalog = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, relPath), 'utf8'));
  for (const suite of Object.values(catalog.suites || {})) {
    suite.enabled = true;
    delete suite.comment;
  }
  for (const name of disabled) {
    catalog.suites[name].enabled = false;
    catalog.suites[name].comment = 'Paused in test fixture';
  }
  return JSON.stringify(catalog, null, 2) + '\n';
}

function makeTempMergeRepo({baseFiles = {}, prChanges = [], extraBaseChanges = [], disableSuites = {}}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'jni-merge-test-'));
  const runGit = (...args) => execFileSync('git', ['-C', dir, ...args], {encoding: 'utf8'}).trim();
  runGit('init', '-q', '-b', 'main');
  runGit('config', 'user.name', 'Test');
  runGit('config', 'user.email', 'test@example.com');
  const apply = (entries) => {
    for (const [rel, content] of entries) {
      const full = path.join(dir, rel);
      if (content === null) {
        fs.rmSync(full, {force: true});
      } else {
        fs.mkdirSync(path.dirname(full), {recursive: true});
        fs.writeFileSync(full, content);
      }
    }
  };
  const gpuCatalog = prepareFixtureCatalog('.github/gpu-ci-suites.json', disableSuites['.github/gpu-ci-suites.json']);
  const cpuCatalog = prepareFixtureCatalog('.github/cpu-ci-suites.json', disableSuites['.github/cpu-ci-suites.json']);
  apply([
    ['.github/gpu-ci-suites.json', gpuCatalog],
    ['.github/cpu-ci-suites.json', cpuCatalog],
    ['README.md', 'base readme\n'],
    ...Object.entries(baseFiles),
  ]);
  runGit('add', '-A');
  runGit('commit', '-q', '-m', 'base');
  const commonBase = runGit('rev-parse', 'HEAD');

  runGit('checkout', '-q', '-b', 'pr-head', commonBase);
  if (prChanges.length > 0) {
    apply(prChanges);
    runGit('add', '-A');
    runGit('commit', '-q', '-m', 'pr change');
  } else {
    runGit('commit', '-q', '--allow-empty', '-m', 'empty pr');
  }
  const headSha = runGit('rev-parse', 'HEAD');

  runGit('checkout', '-q', 'main');
  if (extraBaseChanges.length > 0) {
    apply(extraBaseChanges);
    runGit('add', '-A');
    runGit('commit', '-q', '-m', 'base advance');
  }
  const baseSha = runGit('rev-parse', 'HEAD');
  runGit('merge', '-q', '--no-ff', '--no-edit', 'pr-head');
  const mergeSha = runGit('rev-parse', 'HEAD');
  return {
    dir, baseSha, headSha, mergeSha,
    cleanup: () => fs.rmSync(dir, {recursive: true, force: true}),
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
    pulls: {get: async () => ({data: {
      state: 'open', title: 'Normal PR', head: {sha: HEAD},
      base: {ref: 'release/26.12', sha: BASE}, mergeable: true, merge_commit_sha: MERGE,
    }})},
    git: {getCommit: async () => ({data: {sha: MERGE, parents: [{sha: BASE}, {sha: HEAD}]}})},
  }};
  const res = await resolveMerge({
    github, context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
    core, honorSkipCi: true, sleep: async ms => delays.push(ms),
  });
  assert.deepEqual(res, {baseBranch: 'release/26.12', skipCi: false, mergeSha: MERGE, baseSha: BASE});
  assert.deepEqual(outputs, {
    'base-branch': 'release/26.12', 'skip-ci': 'false', 'merge-sha': MERGE, 'base-sha': BASE,
  });
  assert.deepEqual(delays, []);
});

test('resolveMerge: honors case-insensitive [skip ci] before polling merge_commit_sha', async () => {
  for (const title of ['[skip ci] Update docs', 'Fix typo [SKIP CI]', 'WIP [Skip CI]']) {
    assert.equal(hasSkipCiTitle(title), true);
    const {core, outputs, notices} = makeCore();
    let getCommitCalled = false;
    const github = {rest: {
      pulls: {get: async () => ({data: {
        state: 'open', title, head: {sha: HEAD}, base: {ref: 'main', sha: BASE},
        mergeable: false, merge_commit_sha: null,
      }})},
      git: {getCommit: async () => { getCommitCalled = true; }},
    }};
    const res = await resolveMerge({
      github, context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
      core, honorSkipCi: true, sleep: async () => {},
    });
    assert.deepEqual(res, {baseBranch: 'main', skipCi: true});
    assert.deepEqual(outputs, {'base-branch': 'main', 'skip-ci': 'true'});
    assert.equal(getCommitCalled, false);
    assert.equal(notices.length, 1);
  }
});

test('resolveMerge: retries pending mergeable, transient 404, and tolerates pr.base.sha advancing mid-poll', async () => {
  const {core, outputs} = makeCore();
  const delays = [];
  let prCalls = 0;
  let commitCalls = 0;
  const github = {rest: {
    pulls: {get: async () => {
      prCalls++;
      return {data: {
        state: 'open', title: prCalls === 1 ? 'Old title' : 'Renamed title',
        head: {sha: HEAD},
        base: {ref: 'main', sha: prCalls === 1 ? BASE : BASE2},
        mergeable: prCalls === 1 ? null : true,
        merge_commit_sha: prCalls === 1 ? null : MERGE,
      }};
    }},
    git: {getCommit: async () => {
      if (++commitCalls === 1) throw Object.assign(new Error('Not Found'), {status: 404});
      return {data: {sha: MERGE, parents: [{sha: BASE2}, {sha: HEAD}]}};
    }},
  }};
  await resolveMerge({
    github, context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: HEAD},
    core, baseBranch: 'main', sleep: async ms => delays.push(ms),
  });
  assert.equal(prCalls, 3);
  assert.equal(commitCalls, 2);
  assert.deepEqual(delays, [2000, 5000]);
  assert.deepEqual(outputs, {
    'base-branch': 'main', 'skip-ci': 'false', 'merge-sha': MERGE, 'base-sha': BASE2,
  });
});

test('resolveMerge: distinguishes stale pr.base.sha (identical) and advanced target branch (ahead)', async () => {
  for (const [label, status] of [
    ['stale pr.base.sha snapshot vs live target tip', 'identical'],
    ['target branch advanced past merge_commit_sha first parent', 'ahead'],
  ]) {
    const {core, outputs} = makeCore();
    let seenBasehead;
    const github = {rest: {
      pulls: {get: async () => ({data: {
        state: 'open', title: 'PR', head: {sha: HEAD},
        base: {ref: 'release/26.12', sha: BASE}, mergeable: true, merge_commit_sha: MERGE,
      }})},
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
    assert.equal(seenBasehead, `${BASE2}...refs/heads/release/26.12`, label);
    assert.deepEqual(outputs, {
      'base-branch': 'release/26.12', 'skip-ci': 'false', 'merge-sha': MERGE, 'base-sha': BASE2,
    }, label);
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

test('resolveMerge: rejects swapped parents, non-ancestor base, and exhausted 404 after 6 attempts', async () => {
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

test('selectMergeSuites: diffs only PR changes on verified merge-sha and tolerates base/title drift', async () => {
  // Base adds a JNI source file while PR only edits a README and unit test: must NOT select JNI.
  const docsRepo = makeTempMergeRepo({
    prChanges: [
      ['README.md', 'updated docs\n'],
      ['.github/scripts/gpu-ci/test/only-test.js', '// mock test\n'],
    ],
    extraBaseChanges: [['src/main/java/BaseOnly.java', 'class BaseOnly {}\n']],
  });
  try {
    const {core, outputs} = makeCore();
    await selectMergeSuites({
      github: {rest: {pulls: {get: async () => ({data: {
        number: 42, state: 'open', title: 'Title edited during CI',
        head: {sha: docsRepo.headSha}, base: {ref: 'main', sha: BASE2},
      }})}}},
      context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: docsRepo.headSha},
      core,
      baseBranch: 'main',
      baseSha: docsRepo.baseSha,
      mergeSha: docsRepo.mergeSha,
      catalogPath: '.github/gpu-ci-suites.json',
      selectorJob: 'select',
      selectSuites: localSelectSuites,
      cwd: docsRepo.dir,
    });
    assert.equal(outputs.suites, '[]');
    assert.equal(outputs['required-jobs'], '["select"]');
  } finally {
    docsRepo.cleanup();
  }

  // PR renames a JNI source file into a Markdown path: --no-renames must still select JNI.
  const renameRepo = makeTempMergeRepo({
    baseFiles: {'src/main/java/Moved.java': 'class Moved {}\n'},
    prChanges: [
      ['src/main/java/Moved.java', null],
      ['docs/Moved.md', 'class Moved {}\n'],
    ],
  });
  try {
    const files = changedFilesFromMerge({
      cwd: renameRepo.dir, baseSha: renameRepo.baseSha, mergeSha: renameRepo.mergeSha,
    });
    assert.deepEqual(files.map(f => f.filename).sort(), ['docs/Moved.md', 'src/main/java/Moved.java']);
    const {core, outputs} = makeCore();
    await selectMergeSuites({
      github: {rest: {pulls: {get: async () => ({data: {
        number: 42, state: 'open', title: 'Rename',
        head: {sha: renameRepo.headSha}, base: {ref: 'main', sha: renameRepo.baseSha},
      }})}}},
      context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: renameRepo.headSha},
      core,
      baseBranch: 'main',
      baseSha: renameRepo.baseSha,
      mergeSha: renameRepo.mergeSha,
      catalogPath: '.github/gpu-ci-suites.json',
      selectorJob: 'select',
      selectSuites: localSelectSuites,
      cwd: renameRepo.dir,
    });
    assert.equal(outputs.suites, '["jni"]');
    assert.equal(outputs['required-jobs'], '["select","gpu-test"]');

    // Disabled GPU suites in catalog are skipped cleanly without breaking selection
    const pausedGpuRepo = makeTempMergeRepo({
      prChanges: [['.github/workflows/gpu-ci-worker.yml', '# edited\n']],
      disableSuites: {'.github/gpu-ci-suites.json': ['jni', 'cpp-standalone']},
    });
    try {
      const paused = makeCore();
      await selectMergeSuites({
        github: {rest: {pulls: {get: async () => ({data: {
          number: 42, state: 'open', title: 'Paused GPU suite',
          head: {sha: pausedGpuRepo.headSha}, base: {ref: 'main', sha: pausedGpuRepo.baseSha},
        }})}}},
        context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: pausedGpuRepo.headSha},
        core: paused.core,
        baseBranch: 'main',
        baseSha: pausedGpuRepo.baseSha,
        mergeSha: pausedGpuRepo.mergeSha,
        catalogPath: '.github/gpu-ci-suites.json',
        selectorJob: 'select',
        selectSuites: localSelectSuites,
        cwd: pausedGpuRepo.dir,
      });
      assert.equal(paused.outputs.suites, '[]');
      assert.equal(paused.outputs['required-jobs'], '["select"]');
    } finally {
      pausedGpuRepo.cleanup();
    }

    // Editing cpp/lib/ selects both jni and cpp-standalone
    const cppLibRepo = makeTempMergeRepo({
      prChanges: [['cpp/lib/CMakeLists.txt', '# standalone\n']],
    });
    try {
      const cppLibOut = makeCore();
      await selectMergeSuites({
        github: {rest: {pulls: {get: async () => ({data: {
          number: 42, state: 'open', title: 'cpp/lib change',
          head: {sha: cppLibRepo.headSha}, base: {ref: 'main', sha: cppLibRepo.baseSha},
        }})}}},
        context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: cppLibRepo.headSha},
        core: cppLibOut.core,
        baseBranch: 'main',
        baseSha: cppLibRepo.baseSha,
        mergeSha: cppLibRepo.mergeSha,
        catalogPath: '.github/gpu-ci-suites.json',
        selectorJob: 'select',
        selectSuites: localSelectSuites,
        cwd: cppLibRepo.dir,
      });
      assert.equal(cppLibOut.outputs.suites, '["jni","cpp-standalone"]');
      assert.equal(cppLibOut.outputs['required-jobs'], '["select","gpu-test","cpp-standalone-test"]');
    } finally {
      cppLibRepo.cleanup();
    }

    // Reject checkout verification mismatch and PR head change
    assert.throws(() => verifyMergeCheckout({
      cwd: renameRepo.dir, mergeSha: renameRepo.mergeSha,
      baseSha: renameRepo.headSha, headSha: renameRepo.baseSha,
    }), /merge parents/);

    await assert.rejects(selectMergeSuites({
      github: {rest: {pulls: {get: async () => ({data: {
        number: 42, state: 'open', title: 'Changed head',
        head: {sha: HEAD}, base: {ref: 'main', sha: renameRepo.baseSha},
      }})}}},
      context: {repo: REPO, ref: 'refs/heads/pull-request/42', sha: renameRepo.headSha},
      core: makeCore().core,
      baseBranch: 'main',
      baseSha: renameRepo.baseSha,
      mergeSha: renameRepo.mergeSha,
      catalogPath: '.github/gpu-ci-suites.json',
      selectorJob: 'select',
      selectSuites: localSelectSuites,
      cwd: renameRepo.dir,
    }), /head or target changed/);
  } finally {
    renameRepo.cleanup();
  }
});

test('selectPullRequestSuites (CPU CI): tolerates base advancement and preserves allow-closed-pr', async () => {
  const repo = makeTempMergeRepo({
    prChanges: [['.github/scripts/gpu-ci/merge.js', '// edited\n']],
  });
  try {
    // Open PR where main advanced BOTH before and during selection
    const {core, outputs} = makeCore();
    let prReads = 0;
    let compareCalled = 0;
    await selectPullRequestSuites({
      github: {rest: {
        pulls: {get: async () => ({data: {
          number: 9, state: 'open', title: ++prReads === 1 ? 'Initial' : 'Edited title',
          head: {sha: repo.headSha, repo: {full_name: 'fork/cudf-spark-jni'}},
          base: {ref: 'main', sha: BASE2, repo: {full_name: 'NVIDIA/cudf-spark-jni'}},
        }})},
        repos: {compareCommitsWithBasehead: async ({basehead}) => {
          compareCalled++;
          assert.equal(basehead, `${repo.baseSha}...refs/heads/main`);
          return {data: {status: 'ahead', merge_base_commit: {sha: repo.baseSha}}};
        }},
      }},
      context: {
        eventName: 'pull_request',
        ref: 'refs/pull/9/merge',
        sha: repo.mergeSha,
        repo: REPO,
        payload: {pull_request: {
          number: 9,
          head: {sha: repo.headSha, repo: {full_name: 'fork/cudf-spark-jni'}},
          base: {ref: 'main', sha: repo.baseSha, repo: {full_name: 'NVIDIA/cudf-spark-jni'}},
        }},
      },
      core,
      baseBranch: 'main',
      catalogPath: '.github/cpu-ci-suites.json',
      selectorJob: 'select',
      selectSuites: localSelectSuites,
      allowClosedPr: 'true',
      runAttempt: '1',
      cwd: repo.dir,
    });
    assert.equal(prReads, 2);
    assert.equal(compareCalled, 1);
    assert.deepEqual(JSON.parse(outputs.suites), ['sonar-check', 'gpu-ci-scripts']);
    assert.deepEqual(JSON.parse(outputs['required-jobs']), ['select', 'sonar-check', 'gpu-ci-scripts']);

    // Disabled suite in catalog is skipped cleanly without breaking selection
    const pausedRepo = makeTempMergeRepo({
      prChanges: [['.github/scripts/gpu-ci/merge.js', '// edited\n']],
      disableSuites: {'.github/cpu-ci-suites.json': ['sonar-check']},
    });
    try {
      const paused = makeCore();
      await selectPullRequestSuites({
        github: {rest: {pulls: {get: async () => ({data: {
          number: 9, state: 'open', title: 'Paused suite',
          head: {sha: pausedRepo.headSha, repo: {full_name: 'fork/cudf-spark-jni'}},
          base: {ref: 'main', sha: pausedRepo.baseSha, repo: {full_name: 'NVIDIA/cudf-spark-jni'}},
        }})}}},
        context: {
          eventName: 'pull_request',
          ref: 'refs/pull/9/merge',
          sha: pausedRepo.mergeSha,
          repo: REPO,
          payload: {pull_request: {
            number: 9,
            head: {sha: pausedRepo.headSha, repo: {full_name: 'fork/cudf-spark-jni'}},
            base: {ref: 'main', sha: pausedRepo.baseSha, repo: {full_name: 'NVIDIA/cudf-spark-jni'}},
          }},
        },
        core: paused.core,
        baseBranch: 'main',
        catalogPath: '.github/cpu-ci-suites.json',
        selectorJob: 'select',
        selectSuites: localSelectSuites,
        cwd: pausedRepo.dir,
      });
      assert.deepEqual(JSON.parse(paused.outputs.suites), ['gpu-ci-scripts']);
      assert.deepEqual(JSON.parse(paused.outputs['required-jobs']), ['select', 'gpu-ci-scripts']);
    } finally {
      pausedRepo.cleanup();
    }

    // Closed PR on first attempt cleanly skips work when no open PR shares head
    const closed = makeCore();
    await selectPullRequestSuites({
      github: {rest: {
        pulls: {
          get: async () => ({data: {
            number: 9, state: 'closed', merged: true,
            head: {sha: repo.headSha, repo: {full_name: 'fork/cudf-spark-jni'}},
            base: {ref: 'main', sha: BASE2, repo: {full_name: 'NVIDIA/cudf-spark-jni'}},
          }}),
          list: async () => ({data: [], headers: {}}),
        },
      }},
      context: {
        eventName: 'pull_request',
        ref: 'refs/heads/main',
        sha: repo.mergeSha,
        repo: REPO,
        payload: {pull_request: {
          number: 9,
          head: {sha: repo.headSha, repo: {full_name: 'fork/cudf-spark-jni'}},
          base: {ref: 'main', sha: repo.baseSha, repo: {full_name: 'NVIDIA/cudf-spark-jni'}},
        }},
      },
      core: closed.core,
      baseBranch: 'main',
      catalogPath: '.github/cpu-ci-suites.json',
      selectorJob: 'select',
      selectSuites: localSelectSuites,
      allowClosedPr: 'true',
      runAttempt: '1',
      cwd: repo.dir,
    });
    assert.equal(closed.outputs.suites, '[]');
    assert.equal(closed.outputs['required-jobs'], '["select"]');

    // Closed PR on rerun attempt 2 fails closed
    await assert.rejects(selectPullRequestSuites({
      github: {rest: {pulls: {get: async () => ({data: {
        number: 9, state: 'closed', merged: true,
        head: {sha: repo.headSha, repo: {full_name: 'fork/cudf-spark-jni'}},
        base: {ref: 'main', sha: BASE2, repo: {full_name: 'NVIDIA/cudf-spark-jni'}},
      }})}}},
      context: {
        eventName: 'pull_request',
        ref: 'refs/pull/9/merge',
        sha: repo.mergeSha,
        repo: REPO,
        payload: {pull_request: {
          number: 9,
          head: {sha: repo.headSha, repo: {full_name: 'fork/cudf-spark-jni'}},
          base: {ref: 'main', sha: repo.baseSha, repo: {full_name: 'NVIDIA/cudf-spark-jni'}},
        }},
      },
      core: makeCore().core,
      baseBranch: 'main',
      catalogPath: '.github/cpu-ci-suites.json',
      selectorJob: 'select',
      selectSuites: localSelectSuites,
      allowClosedPr: 'true',
      runAttempt: '2',
      cwd: repo.dir,
    }), /eligible closed PR/);
  } finally {
    repo.cleanup();
  }
});

test('worker verification: accepts updated target base branch in test mode and preserves cache mode', async () => {
  const saved = {...process.env};
  try {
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
