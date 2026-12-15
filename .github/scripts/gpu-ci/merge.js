// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use strict';

const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');

const SHA_RE = /^[0-9a-f]{40}$/i;
const VALID_JOB_RE = /^[a-zA-Z_][a-zA-Z0-9_-]*$/;
const POLL_DELAYS_MS = [0, 2000, 5000, 5000, 5000, 5000];
const GIT_MAX_BUFFER = 64 * 1024 * 1024;
const defaultSleep = ms => new Promise(resolve => setTimeout(resolve, ms));

function normalizeSha(value) {
  return typeof value === 'string' && SHA_RE.test(value) ? value.toLowerCase() : null;
}

function isSupportedJniBase(ref) {
  return ref === 'main' || /^release\/[0-9]{2}\.[0-9]{2}$/.test(ref || '');
}

function hasSkipCiTitle(title) {
  return /\[skip ci\]/i.test(typeof title === 'string' ? title : '');
}

function git(cwd, args) {
  return execFileSync('git', ['--no-replace-objects', '-C', cwd, ...args], {
    encoding: 'utf8',
    maxBuffer: GIT_MAX_BUFFER,
  });
}

function withRequest(params, request) {
  return request ? {...params, request: request()} : params;
}

async function isAncestorOfBranch({
  github, repo, baseSha, baseBranch, allowNotFound = false, request,
}) {
  const normalized = normalizeSha(baseSha);
  if (!normalized) return false;
  let lineage;
  try {
    ({data: lineage} = await github.rest.repos.compareCommitsWithBasehead(withRequest({
      ...repo, basehead: `${normalized}...refs/heads/${baseBranch}`, per_page: 1,
    }, request)));
  } catch (err) {
    if (allowNotFound && err?.status === 404) return false;
    throw err;
  }
  return ['ahead', 'identical'].includes(lineage.status) &&
    normalizeSha(lineage.merge_base_commit?.sha) === normalized;
}

async function verifyMergeLineage({
  github, repo, baseBranch, baseSha, mergeSha, headSha, prBaseSha, request,
}) {
  const normBase = normalizeSha(baseSha);
  const normMerge = normalizeSha(mergeSha);
  const normHead = normalizeSha(headSha);
  if (!normBase || !normMerge || !normHead) {
    throw new Error('Selected merge commit or parent SHA is invalid');
  }
  if (normBase !== normalizeSha(prBaseSha)) {
    const ancestor = await isAncestorOfBranch({
      github, repo, baseSha: normBase, baseBranch, request,
    });
    if (!ancestor) {
      throw new Error(`Selected base ${normBase} is not an ancestor of ${baseBranch}`);
    }
  }
  const {data: commit} = await github.rest.git.getCommit(withRequest({
    ...repo, commit_sha: normMerge,
  }, request));
  const parents = (commit.parents || []).map(p => normalizeSha(p?.sha));
  if (normalizeSha(commit.sha) !== normMerge || parents.length !== 2 ||
      parents[0] !== normBase || parents[1] !== normHead) {
    throw new Error('Selected merge commit does not match the trusted base and approved PR head');
  }
}

function verifyMergeCheckout({cwd, mergeSha, baseSha, headSha}) {
  const normMerge = normalizeSha(mergeSha);
  const normBase = normalizeSha(baseSha);
  const normHead = normalizeSha(headSha);
  if (!normMerge || !normBase || !normHead) {
    throw new Error('Expected 40-hex SHAs for merge checkout verification');
  }
  const actualHead = normalizeSha(git(cwd, ['rev-parse', '--verify', 'HEAD^{commit}']).trim());
  if (actualHead !== normMerge) {
    throw new Error(`Checked-out HEAD ${actualHead} does not match verified merge ${normMerge}`);
  }
  const parents = git(cwd, ['show', '-s', '--format=%P', 'HEAD']).trim().split(/\s+/).filter(Boolean)
    .map(normalizeSha);
  if (parents.length !== 2 || parents[0] !== normBase || parents[1] !== normHead) {
    throw new Error(
      `Checked-out merge parents [${parents.join(', ')}] do not match [${normBase}, ${normHead}]`,
    );
  }
}

function changedFilesFromMerge({cwd, baseSha, mergeSha}) {
  const normBase = normalizeSha(baseSha);
  const normMerge = normalizeSha(mergeSha);
  if (!normBase || !normMerge) {
    throw new Error('Expected 40-hex SHAs to compute PR merge diff');
  }
  const output = git(cwd, [
    '-c', 'core.quotePath=false',
    'diff', '--no-renames', '--no-ext-diff', '--no-textconv',
    '--ignore-submodules=none', '--name-only', '-z',
    normBase, normMerge, '--',
  ]);
  return output.split('\0').filter(Boolean).map(filename => ({filename}));
}

async function resolveMerge({
  github, context, core, baseBranch, validateBase = isSupportedJniBase,
  honorSkipCi = false, sleep = defaultSleep, request,
}) {
  const match = /^refs\/heads\/pull-request\/([1-9][0-9]*)$/.exec(context.ref || '');
  if (!match) throw new Error('Expected an approved copied PR');
  const headSha = normalizeSha(context.sha);
  if (!headSha) throw new Error('Expected a 40-hex approved PR head SHA');
  if (baseBranch !== undefined && !validateBase(baseBranch)) {
    throw new Error(`Unsupported JNI target branch: ${baseBranch}`);
  }
  const pull_number = Number(match[1]);
  let resolvedBaseBranch = baseBranch;
  for (const delay of POLL_DELAYS_MS) {
    if (delay) await sleep(delay);
    const {data: pr} = await github.rest.pulls.get(withRequest({
      ...context.repo, pull_number,
    }, request));
    if (pr.state !== 'open' || normalizeSha(pr.head?.sha) !== headSha) {
      throw new Error('PR head or target changed during suite selection');
    }
    const prBaseRef = pr.base?.ref;
    if (resolvedBaseBranch === undefined) {
      if (!validateBase(prBaseRef)) {
        throw new Error(`Unsupported JNI target branch: ${prBaseRef}`);
      }
      resolvedBaseBranch = prBaseRef;
    } else if (prBaseRef !== resolvedBaseBranch) {
      throw new Error('PR head or target changed during suite selection');
    }
    if (honorSkipCi && hasSkipCiTitle(pr.title)) {
      core.setOutput('base-branch', resolvedBaseBranch);
      core.setOutput('skip-ci', 'true');
      core.notice?.('CI skipped: PR title contains [skip ci]');
      return {baseBranch: resolvedBaseBranch, skipCi: true};
    }
    const prBaseSha = normalizeSha(pr.base?.sha);
    if (!prBaseSha) throw new Error('Invalid PR base SHA');
    if (pr.mergeable === false) {
      throw new Error(`PR #${pull_number} has merge conflicts against ${resolvedBaseBranch}`);
    }
    const mergeSha = normalizeSha(pr.merge_commit_sha);
    if (pr.mergeable !== true || !mergeSha) continue;
    let commit;
    try {
      ({data: commit} = await github.rest.git.getCommit(withRequest({
        ...context.repo, commit_sha: mergeSha,
      }, request)));
    } catch (err) {
      if (err?.status === 404) continue;
      throw err;
    }
    const parents = (commit.parents || []).map(p => normalizeSha(p?.sha));
    if (normalizeSha(commit.sha) !== mergeSha || parents.length !== 2 || parents[1] !== headSha) {
      continue;
    }
    // Fast path: merge commit first parent matches the observed PR base snapshot.
    // Fallback: if the target branch or PR base snapshot moved concurrently, accept
    // parents[0] once compare proves it is an ancestor of refs/heads/<target>.
    let baseSha = prBaseSha;
    if (parents[0] !== baseSha) {
      const ancestor = await isAncestorOfBranch({
        github, repo: context.repo, baseSha: parents[0], baseBranch: resolvedBaseBranch,
        allowNotFound: true, request,
      });
      if (!ancestor) continue;
      baseSha = parents[0];
    }
    core.setOutput('base-branch', resolvedBaseBranch);
    core.setOutput('skip-ci', 'false');
    core.setOutput('merge-sha', mergeSha);
    core.setOutput('base-sha', baseSha);
    return {baseBranch: resolvedBaseBranch, skipCi: false, mergeSha, baseSha};
  }
  throw new Error(`PR #${pull_number} test merge commit is not ready; rerun CI`);
}

async function emitSelection({core, prNumber, headSha, suites, catalog, selectorJob, closed = false}) {
  for (const [name, suite] of Object.entries(catalog.suites)) {
    if (suite.enabled === false) core.info?.(`Suite ${name} is disabled: ${suite.comment}`);
  }
  core.setOutput('suites', JSON.stringify(suites));
  core.setOutput('required-jobs', JSON.stringify([
    ...new Set([selectorJob, ...suites.flatMap(name => catalog.suites[name].jobs)]),
  ]));
  if (core.summary?.addHeading) {
    await core.summary.addHeading('Test suite selection')
      .addRaw(`PR #${prNumber}, head ${headSha}: ${closed ? 'PR closed before selection finished; no work scheduled' :
        suites.join(', ') || 'no enabled suites affected'}`)
      .write();
  }
}

async function selectMergeSuites({
  github, context, core, baseBranch, baseSha, mergeSha,
  catalogPath, selectorJob, selectSuites, cwd = process.cwd(),
}) {
  const match = /^refs\/heads\/pull-request\/([1-9][0-9]*)$/.exec(context.ref || '');
  if (!match) throw new Error('Expected an approved copied PR');
  if (typeof baseBranch !== 'string' || !baseBranch.trim() || !VALID_JOB_RE.test(selectorJob || '')) {
    throw new Error('A base-branch and valid selector-job ID are required');
  }
  const headSha = normalizeSha(context.sha);
  if (!headSha) throw new Error('Expected a 40-hex approved PR head SHA');
  const pull_number = Number(match[1]);
  verifyMergeCheckout({cwd, mergeSha, baseSha, headSha});
  const catalog = JSON.parse(fs.readFileSync(path.resolve(cwd, catalogPath), 'utf8'));
  const files = changedFilesFromMerge({cwd, baseSha, mergeSha});
  const suites = selectSuites(files, catalog);
  const {data: current} = await github.rest.pulls.get({...context.repo, pull_number});
  if (current.state !== 'open' || current.number !== pull_number ||
      normalizeSha(current.head?.sha) !== headSha || current.base?.ref !== baseBranch) {
    throw new Error('PR head or target changed during suite selection; rerun for the current PR head');
  }
  await emitSelection({core, prNumber: pull_number, headSha, suites, catalog, selectorJob});
  return {suites, files};
}

function isClosedEventPr(pr, context) {
  if (pr.state !== 'closed' || !normalizeSha(pr.head?.sha) || !normalizeSha(pr.base?.sha)) {
    return false;
  }
  const pullRef = `refs/pull/${pr.number}`;
  const refs = [undefined, '', `${pullRef}/merge`, `${pullRef}/head`];
  if (pr.merged === true) refs.push(`refs/heads/${pr.base.ref}`);
  if (!refs.includes(context.ref)) return false;
  const repo = `${context.repo.owner}/${context.repo.repo}`;
  const eventPr = context.payload.pull_request;
  return pr.base.repo?.full_name === repo && eventPr.base?.repo?.full_name === repo &&
    Boolean(pr.head.repo?.full_name) && pr.head.repo.full_name === eventPr.head?.repo?.full_name;
}

async function assertNoOpenHead(github, repo, sha) {
  const normSha = normalizeSha(sha);
  const {data, headers} = await github.rest.pulls.list({...repo, state: 'open', per_page: 100, page: 1});
  if (!Array.isArray(data) || data.length >= 100 || !headers || Object.hasOwn(headers, 'link')) {
    throw new Error('Open PR inventory not confirmed in one page; refusing to skip suites');
  }
  if (data.some(pull => !normalizeSha(pull?.head?.sha) || normalizeSha(pull.head.sha) === normSha)) {
    throw new Error('Cannot exclude an open PR using this head SHA; refusing to skip suites');
  }
}

async function selectPullRequestSuites({
  github, context, core, baseBranch, catalogPath, selectorJob, selectSuites,
  allowClosedPr = 'false', runAttempt = '1', cwd = process.cwd(),
}) {
  if (typeof baseBranch !== 'string' || !baseBranch.trim() || !VALID_JOB_RE.test(selectorJob || '')) {
    throw new Error('A base-branch and valid selector-job ID are required');
  }
  if (!['true', 'false'].includes(allowClosedPr)) {
    throw new Error('allow-closed-pr must be true or false');
  }
  const eventPr = context.eventName === 'pull_request' ? context.payload?.pull_request : undefined;
  const pull_number = eventPr?.number;
  if (!Number.isSafeInteger(pull_number) || pull_number <= 0) {
    throw new Error('Suite selection requires a valid pull_request number');
  }
  const canSkipClosed = allowClosedPr === 'true' && String(runAttempt) === '1';
  const nonMergeRef = context.ref !== `refs/pull/${pull_number}/merge`;
  const mergeRefError = 'Suite selection requires an open pull_request merge ref';
  if (nonMergeRef && !canSkipClosed) throw new Error(mergeRefError);

  const {data: pr} = await github.rest.pulls.get({...context.repo, pull_number});
  if (pr.base?.ref !== baseBranch || eventPr.base?.ref !== baseBranch) {
    throw new Error(`Suite selection only supports PRs targeting ${baseBranch}`);
  }
  const headSha = normalizeSha(eventPr.head?.sha);
  if (pr.number !== pull_number || !headSha || headSha !== normalizeSha(pr.head?.sha)) {
    throw new Error('Workflow does not match the PR number and head');
  }
  const catalog = JSON.parse(fs.readFileSync(path.resolve(cwd, catalogPath), 'utf8'));
  let current = pr;
  let suites;
  if (pr.state === 'open') {
    if (nonMergeRef) throw new Error(mergeRefError);
    const mergeSha = normalizeSha(context.sha);
    if (!mergeSha) throw new Error('Expected a 40-hex PR merge commit SHA');
    const actualHead = normalizeSha(git(cwd, ['rev-parse', '--verify', 'HEAD^{commit}']).trim());
    if (actualHead !== mergeSha) {
      throw new Error(`Checked-out HEAD ${actualHead} does not match PR merge ${mergeSha}`);
    }
    const parents = git(cwd, ['show', '-s', '--format=%P', 'HEAD']).trim().split(/\s+/).filter(Boolean)
      .map(normalizeSha);
    if (parents.length !== 2 || !parents[0] || parents[1] !== headSha) {
      throw new Error('Checked-out pull_request merge commit does not match the PR head');
    }
    const baseSha = parents[0];
    if (baseSha !== normalizeSha(pr.base?.sha)) {
      const ancestor = await isAncestorOfBranch({
        github, repo: context.repo, baseSha, baseBranch,
      });
      if (!ancestor) {
        throw new Error(`PR merge base ${baseSha} is not an ancestor of ${baseBranch}`);
      }
    }
    const files = changedFilesFromMerge({cwd, baseSha, mergeSha});
    suites = selectSuites(files, catalog);
    current = (await github.rest.pulls.get({...context.repo, pull_number})).data;
    if (current.number !== pr.number || normalizeSha(current.head?.sha) !== headSha ||
        current.base?.ref !== baseBranch) {
      throw new Error('PR head or target changed during suite selection; rerun for the current PR head');
    }
  }
  if (current.state !== 'open') {
    if (!canSkipClosed || !isClosedEventPr(current, context)) {
      throw new Error('Workflow does not match the head of an open PR or an eligible closed PR');
    }
    await assertNoOpenHead(github, context.repo, current.head.sha);
    suites = selectSuites([], catalog);
  }
  await emitSelection({
    core, prNumber: pull_number, headSha, suites, catalog, selectorJob,
    closed: current.state !== 'open',
  });
  return {suites, closed: current.state !== 'open'};
}

module.exports = {
  POLL_DELAYS_MS,
  SHA_RE,
  changedFilesFromMerge,
  hasSkipCiTitle,
  isAncestorOfBranch,
  isSupportedJniBase,
  normalizeSha,
  resolveMerge,
  selectMergeSuites,
  selectPullRequestSuites,
  verifyMergeCheckout,
  verifyMergeLineage,
};
