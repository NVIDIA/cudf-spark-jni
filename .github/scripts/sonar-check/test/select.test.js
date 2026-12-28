// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const select = require('../select.js');

const root = path.resolve(__dirname, '../../../..');
const approvedSha = execFileSync('git', ['--no-replace-objects', '-C', root, 'rev-parse', '--verify', 'HEAD^{commit}'], {
  encoding: 'utf8', timeout: 10000, maxBuffer: 1024,
}).trim();
const sonarCatalog = fs.readFileSync(path.join(root, '.github/sonar-paths.json'), 'utf8');
const repository = 'NVIDIA/cudf-spark-jni';
const modified = filename => ({ filename, status: 'modified' });

// Build a single reusable temp git repo and create isolated merge commits per test case.
const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sonar-select-test-'));
test.after(() => fs.rmSync(tempDir, { recursive: true, force: true }));

function git(...args) {
  return execFileSync('git', ['--no-replace-objects', '-C', tempDir, ...args], {
    encoding: 'utf8', timeout: 10000, maxBuffer: 8 * 1024 * 1024,
  }).trim();
}

git('init', '-q', '-b', 'seed');
git('config', 'user.name', 'Test');
git('config', 'user.email', 'test@example.com');
fs.mkdirSync(path.join(tempDir, '.github'), { recursive: true });
fs.writeFileSync(path.join(tempDir, '.github/sonar-paths.json'), sonarCatalog);
git('add', '-A');
git('commit', '-q', '-m', 'seed');
const seedSha = git('rev-parse', 'HEAD');

let caseIndex = 0;
function buildMergeForFiles(files) {
  const id = ++caseIndex;
  git('checkout', '-q', '--detach', seedSha);
  git('clean', '-fdx', '-q');
  const write = (rel, body) => {
    const full = path.join(tempDir, rel);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    fs.writeFileSync(full, body);
  };
  for (const file of files) {
    if (file.status === 'removed') {
      write(file.filename, `base ${id}\n`);
    } else if (file.status === 'renamed') {
      write(file.previous_filename, `renamed ${id}\n`);
    }
  }
  git('add', '-A');
  git('commit', '-q', '--allow-empty', '-m', `base-${id}`);
  const baseSha = git('rev-parse', 'HEAD');

  git('checkout', '-q', '--detach', baseSha);
  for (const file of files) {
    if (file.status === 'removed') {
      fs.rmSync(path.join(tempDir, file.filename), { force: true });
    } else if (file.status === 'renamed') {
      fs.rmSync(path.join(tempDir, file.previous_filename), { force: true });
      write(file.filename, `renamed ${id}\n`);
    } else {
      write(file.filename, `modified ${id}\n`);
    }
  }
  git('add', '-A');
  git('commit', '-q', '--allow-empty', '-m', `head-${id}`);
  const headSha = git('rev-parse', 'HEAD');

  git('checkout', '-q', '--detach', baseSha);
  git('merge', '-q', '--no-ff', '--no-edit', headSha);
  const mergeSha = git('rev-parse', 'HEAD');
  return { baseSha, headSha, mergeSha };
}

function fixture(files = [modified('src/Example.java')], { useRepoHead = false } = {}) {
  const commits = useRepoHead
    ? { baseSha: 'c'.repeat(40), headSha: approvedSha, mergeSha: 'd'.repeat(40) }
    : buildMergeForFiles(files);
  const sha = commits.headSha;
  const otherSha = sha === 'a'.repeat(40) ? 'b'.repeat(40) : 'a'.repeat(40);
  const pr = {
    number: 7, state: 'open', title: 'Update source', changed_files: files.length,
    base: { ref: 'release/26.12', sha: commits.baseSha, repo: { full_name: repository } },
    head: { sha, ref: 'feature/sonar-check', repo: { full_name: 'contributor/cudf-spark-jni' } },
  };
  const outputs = {};
  const calls = { pr: [], commit: [], compare: [] };
  const args = {
    initial: true,
    env: {
      GITHUB_REPOSITORY: repository,
      APPROVED_SHA: sha,
      APPROVED_BASE_REF: 'release/26.12',
      PR_NUMBER: '7',
      MERGE_DIR: tempDir,
      WORKFLOW_DIR: root,
      MERGE_SHA: commits.mergeSha,
      BASE_SHA: commits.baseSha,
      TITLE_SKIP: 'false',
    },
    context: {
      eventName: 'push', ref: 'refs/heads/pull-request/7', sha,
      repo: { owner: 'NVIDIA', repo: 'cudf-spark-jni' },
      payload: { deleted: false, after: sha, repository: { full_name: repository } },
    },
    core: {
      setOutput(name, value) { outputs[name] = value; },
      notice() {},
    },
    github: { rest: {
      pulls: {
        async get(request) {
          calls.pr.push(request);
          return { data: structuredClone(pr) };
        },
      },
      git: {
        async getCommit(request) {
          calls.commit.push(request);
          return { data: {
            sha: commits.mergeSha,
            parents: [{ sha: commits.baseSha }, { sha }],
          } };
        },
      },
      repos: {
        async compareCommitsWithBasehead(request) {
          calls.compare.push(request);
          return { data: { status: 'ahead', merge_base_commit: { sha: commits.baseSha } } };
        },
      },
    } },
  };
  return { args, pr, outputs, calls, commits, sha, otherSha };
}

async function rejected(f, error) {
  await assert.rejects(select(f.args), error);
  assert.deepEqual(f.outputs, {}, 'Rejected observations must not publish a selection.');
}

test('selects the verified PR merge commit for both supported targets', async t => {
  for (const base of ['main', 'release/26.12']) {
    await t.test(base, async () => {
      const f = fixture();
      f.pr.base.ref = base;
      f.args.env.APPROVED_BASE_REF = base;
      await select(f.args);
      assert.deepEqual(f.outputs, {
        'pr-number': '7',
        sha: f.sha,
        'merge-sha': f.commits.mergeSha,
        'base-sha': f.commits.baseSha,
        branch: 'feature/sonar-check',
        'base-ref': base,
        'run-scan': 'true',
        reason: 'code-changes',
        'title-skip': 'false',
        'trusted-sha': f.commits.mergeSha,
      });
      assert.equal(f.calls.pr.length, 2);
      for (const request of f.calls.pr) {
        assert.equal(request.pull_number, 7);
        assert(request.request.timeout > 0 && request.request.timeout <= 10000);
      }
    });
  }
});

test('uses the actual catalog for source, documentation, Dockerfile and vendor paths', async t => {
  const cases = [
    ['src/Example.java', true], ['src/Example.scala', true],
    ['src/native.c', true], ['src/native.cpp', true], ['src/native.hpp', true],
    ['ci/build.py', true], ['ci/build.sh', true], ['ci/build.js', true],
    ['pom.xml', true], ['.env', true],
    ['.github/workflows/build.yml', false], ['.github/workflows/gpu-ci.yml', false],
    ['.github/workflows/nested/build.yaml', false], ['.github/workflows/sonar-check.yml', true],
    ['.github/scripts/sonar-check/select.js', true], ['.github/scripts/sonar-check/build.sh', true],
    ['.github/scripts/sonar-check/scan.py', true], ['.github/scripts/sonar-check/README.md', false],
    ['.github/scripts/gpu-ci/run.sh', true], ['.github/scripts/gpu-ci/image.py', true],
    ['.github/scripts/gpu-ci/cache.js', true], ['.github/scripts/gpu-ci/merge.js', true],
    ['.github/workflows/action-helper/entrypoint.sh', true], ['.github/workflows/action-helper/python/utils.py', true],
    ['README.md', false], ['guide.rst', false], ['notes.txt', false],
    ['docs/example.java', false], ['.github/workflows/docs/example.yaml', false],
    ['.github/workflows/README.yml', false], ['module/ReadMe.html', false],
    ['Dockerfile', false], ['build/Dockerfile.devel', false],
    ['.github/workflows/action-helper/Dockerfile', false],
    ['.devcontainer/Dockerfile.js', false], ['application.dockerfile', false],
    ['thirdparty/Example.java', false], ['target/Example.java', false],
    ['src/main/cpp/CMakeLists.txt', false],
  ];
  for (const [filename, expected] of cases) {
    await t.test(filename, async () => {
      const f = fixture([modified(filename)]);
      await select(f.args);
      assert.equal(f.outputs['run-scan'], String(expected));
      assert.equal(f.outputs.reason, expected ? 'code-changes' : 'no-code-changes');
    });
  }
});

test('handles both rename paths, deletions, empty diffs and mixed changes', async t => {
  const cases = [
    ['code moved into docs', [{ filename: 'docs/Example.java', previous_filename: 'src/Example.java', status: 'renamed' }], true],
    ['docs moved into code', [{ filename: 'src/Example.java', previous_filename: 'docs/Example.java', status: 'renamed' }], true],
    ['Dockerfile rename', [{ filename: '.devcontainer/Dockerfile.sh', previous_filename: 'Dockerfile', status: 'renamed' }], false],
    ['deleted source', [{ filename: 'src/Example.java', status: 'removed' }], true],
    ['deleted Dockerfile', [{ filename: 'Dockerfile', status: 'removed' }], false],
    ['archived unrelated workflow', [{ filename: '.github/workflows/blossom-ci.yml.deprecated', previous_filename: '.github/workflows/blossom-ci.yml', status: 'renamed' }], false],
    ['deleted unrelated workflow', [{ filename: '.github/workflows/gpu-ci.yml', status: 'removed' }], false],
    ['deleted Sonar workflow', [{ filename: '.github/workflows/sonar-check.yml', status: 'removed' }], true],
    ['renamed Sonar workflow', [{ filename: '.github/workflows/sonar-check.yml.deprecated', previous_filename: '.github/workflows/sonar-check.yml', status: 'renamed' }], true],
    ['renamed into Sonar workflow', [{ filename: '.github/workflows/sonar-check.yml', previous_filename: '.github/workflows/build.yml', status: 'renamed' }], true],
    ['empty diff', [], false],
    ['docs and Dockerfile', [modified('README.md'), modified('Dockerfile')], false],
    ['mixed source and docs', [modified('README.md'), modified('src/Example.java')], true],
    ['mixed source and vendor', [modified('thirdparty/A.java'), modified('src/native.h')], true],
    ['mixed source and unrelated workflow', [modified('.github/workflows/gpu-ci.yml'), modified('src/Example.java')], true],
    ['workflow and its script', [modified('.github/workflows/gpu-ci.yml'), modified('.github/scripts/gpu-ci/run.sh')], true],
  ];
  for (const [name, files, expected] of cases) {
    await t.test(name, async () => {
      const f = fixture(files);
      await select(f.args);
      assert.equal(f.outputs['run-scan'], String(expected));
    });
  }
});

test('skips the Blossom retirement diff with documentation and unrelated CI changes', async () => {
  const f = fixture([
    modified('.github/AGENTS.md'),
    modified('.github/cpu-ci-suites.json'),
    modified('.github/scripts/gpu-ci/README.md'),
    {
      filename: '.github/workflows/blossom-ci.yml.deprecated',
      previous_filename: '.github/workflows/blossom-ci.yml',
      status: 'renamed',
    },
    modified('.github/workflows/gpu-ci.yml'),
    modified('CONTRIBUTING.md'),
    modified('ci/README.md'),
  ]);
  await select(f.args);
  assert.equal(f.outputs['run-scan'], 'false');
  assert.equal(f.outputs.reason, 'no-code-changes');
});

test('honors pinned bootstrap title skip even if title changes between resolve and select', async t => {
  for (const [label, title] of [
    ['title still has [skip ci]', '[skip ci] Update source'],
    ['[skip ci] removed after resolve', 'Update source'],
  ]) {
    await t.test(label, async () => {
      const f = fixture([], { useRepoHead: true });
      f.pr.title = title;
      f.args.env.TITLE_SKIP = 'true';
      f.args.env.MERGE_SHA = '';
      f.args.env.BASE_SHA = '';
      await select(f.args);
      assert.equal(f.outputs['run-scan'], 'false');
      assert.equal(f.outputs.reason, 'title-skip');
      assert.equal(f.outputs['title-skip'], 'true');
      assert.equal(f.outputs['trusted-sha'], approvedSha);
      assert.equal(f.calls.pr.length, 1);
    });
  }

  await t.test('[skip ci] added after resolve still completes verified merge selection', async () => {
    const f = fixture([modified('src/Example.java')]);
    f.pr.title = '[skip ci] Update source';
    f.args.env.TITLE_SKIP = 'false';
    await select(f.args);
    assert.equal(f.outputs['run-scan'], 'true');
    assert.equal(f.outputs.reason, 'code-changes');
    assert.equal(f.outputs['title-skip'], 'false');
    assert.equal(f.outputs['trusted-sha'], f.commits.mergeSha);
    assert.equal(f.calls.pr.length, 2);
  });
});

test('rejects unrelated events and inconsistent copied-push identities before API reads', async t => {
  const cases = [
    ['PR event', f => { f.args.context.eventName = 'pull_request'; }],
    ['main push', f => { f.args.context.ref = 'refs/heads/main'; }],
    ['invalid PR number', f => { f.args.context.ref = 'refs/heads/pull-request/0'; }],
    ['deleted ref', f => { f.args.context.payload.deleted = true; }],
    ['missing deletion state', f => { delete f.args.context.payload.deleted; }],
    ['different pushed SHA', f => { f.args.context.payload.after = f.otherSha; }],
    ['short context SHA', f => { f.args.context.sha = '1234'; }],
    ['foreign repository', f => { f.args.context.payload.repository.full_name = 'contributor/cudf-spark-jni'; }],
  ];
  for (const [name, change] of cases) {
    await t.test(name, async () => {
      const f = fixture([], { useRepoHead: true });
      change(f);
      await rejected(f, /non-deleted push of an exact commit/);
      assert.deepEqual(f.calls.pr, []);
    });
  }
});

test('rejects stale or unsupported PR metadata and invalid merge checkout', async t => {
  for (const [name, change, error] of [
    ['advanced head', f => { f.pr.head.sha = f.otherSha; }, /expected head=.*observed state=open, head=/],
    ['closed PR', f => { f.pr.state = 'closed'; }, /observed state=closed/],
    ['unsupported base', f => { f.pr.base.ref = 'release/25.12'; f.args.env.APPROVED_BASE_REF = 'release/25.12'; }, /observed target "release\/25.12"/],
    ['retargeted between resolve and select', f => { f.pr.base.ref = 'main'; f.args.env.APPROVED_BASE_REF = 'release/26.12'; }, /expected head=.*target=release\/26.12.*target=main/],
    ['missing bootstrap base', f => { delete f.args.env.APPROVED_BASE_REF; }, /observed target undefined/],
    ['missing bootstrap skip decision', f => { delete f.args.env.TITLE_SKIP; }, /requires TITLE_SKIP/],
    ['invalid bootstrap skip decision', f => { f.args.env.TITLE_SKIP = 'maybe'; }, /requires TITLE_SKIP/],
    ['foreign base repository', f => { f.pr.base.repo.full_name = 'contributor/cudf-spark-jni'; }, /invalid metadata/],
    ['missing title', f => { delete f.pr.title; }, /invalid metadata/],
    ['scanner substitution branch', f => { f.pr.head.ref = 'feature-${env.VALUE}'; }, /property expansion/],
    ['missing merge sha', f => { f.args.env.MERGE_SHA = ''; }, /verified MERGE_SHA and BASE_SHA/],
    ['mismatched merge HEAD', f => { f.args.env.MERGE_SHA = f.otherSha; }, /Checked-out HEAD/],
    ['mismatched merge parents', f => { f.args.env.BASE_SHA = f.otherSha; }, /merge parents/],
  ]) {
    await t.test(name, async () => {
      const f = fixture();
      change(f);
      await rejected(f, error);
    });
  }
});

test('tolerates base advancement and title edits during selection while rejecting head/target changes', async t => {
  await t.test('base SHA advance and title edit succeed', async () => {
    const f = fixture();
    const before = structuredClone(f.pr);
    const after = structuredClone(f.pr);
    after.base.sha = f.otherSha;
    after.title = 'Polished PR title during CI';
    after.changed_files = 99;
    let reads = 0;
    f.args.github.rest.pulls.get = async () => ({ data: ++reads === 1 ? before : after });
    await select(f.args);
    assert.equal(reads, 2);
    assert.equal(f.outputs['run-scan'], 'true');
  });

  for (const [name, change, error] of [
    ['head', (pr, other) => { pr.head.sha = other; }, /expected head=.*observed state=open, head=/],
    ['target', pr => { pr.base.ref = 'main'; }, /expected head=.*target=release\/26.12.*target=main/],
    ['closed', pr => { pr.state = 'closed'; }, /observed state=closed/],
  ]) {
    await t.test(name, async () => {
      const f = fixture();
      const before = structuredClone(f.pr);
      const after = structuredClone(f.pr);
      change(after, f.otherSha);
      let reads = 0;
      f.args.github.rest.pulls.get = async () => ({ data: ++reads === 1 ? before : after });
      await rejected(f, error);
      assert.equal(reads, 2);
    });
  }
});

test('preserves API failures without reporting a successful skip or retrying', async () => {
  const f = fixture();
  const error = Object.assign(new Error('GitHub get returned HTTP 503'), { status: 503 });
  let requests = 0;
  f.args.github.rest.pulls.get = async () => { requests++; throw error; };
  await rejected(f, actual => actual === error);
  assert.equal(requests, 1);
});

test('noninitial checks bind head, target, PR and merge lineage while tolerating base advance and title edits', async t => {
  for (const base of ['main', 'release/26.12']) {
    await t.test(`${base} with advanced base and edited title`, async () => {
      const f = fixture();
      f.args.initial = false;
      f.pr.base.ref = base;
      f.pr.base.sha = f.otherSha;
      f.pr.title = 'Updated title while queued';
      f.args.env.APPROVED_BASE_REF = base;
      await select(f.args);
      assert.deepEqual(f.outputs, {});
      assert.equal(f.calls.pr.length, 1);
      assert.equal(f.calls.compare.length, 1);
      assert.equal(f.calls.commit.length, 1);
    });
  }
  for (const [name, change, error] of [
    ['advanced head', f => { f.pr.head.sha = f.otherSha; }, /expected head=.*observed state=open, head=/],
    ['retargeted PR', f => { f.pr.base.ref = 'main'; }, /expected head=.*target=release\/26.12.*target=main/],
    ['different selected SHA', f => { f.args.env.APPROVED_SHA = f.otherSha; }, /does not match the selected PR revision/],
    ['different selected PR', f => { f.args.env.PR_NUMBER = '8'; }, /does not match the selected PR revision/],
    ['missing selected base', f => { delete f.args.env.APPROVED_BASE_REF; }, /observed target undefined/],
    ['non-ancestor base', f => {
      f.pr.base.sha = f.otherSha;
      f.args.github.rest.repos.compareCommitsWithBasehead = async () => ({
        data: { status: 'diverged', merge_base_commit: { sha: f.otherSha } },
      });
    }, /not an ancestor/],
    ['wrong merge parents', f => {
      f.args.github.rest.git.getCommit = async () => ({
        data: { sha: f.commits.mergeSha, parents: [{ sha: f.commits.baseSha }, { sha: f.otherSha }] },
      });
    }, /does not match the trusted base and approved PR head/],
  ]) {
    await t.test(name, async () => {
      const f = fixture();
      f.args.initial = false;
      change(f);
      await rejected(f, error);
    });
  }
});
