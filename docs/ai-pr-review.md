# AI PR Review

InfiniOps uses `/ai-pr-review` as an opt-in GitHub Actions slash command. The review follows the repository root `REVIEW.md`, posts advisory findings on the pull request, and does not replace maintainer review, required approvals, or CI.

## How it works

A repository owner, member, or collaborator posts this comment on a pull request:

```text
/ai-pr-review
```

The command can also be rerun manually:

```text
/ai-pr-review --recheck
```

For every invocation, the workflow:

1. Adds an `eyes` reaction to the triggering comment.
2. Collects PR metadata, changed files, the diff, commits, issue comments, review comments, reviews, and check summaries through the GitHub REST API.
3. Stores an immutable context artifact and records the PR head SHA observed at trigger time.
4. Runs a read-only Codex review using the trusted review policy from the repository default branch and `REVIEW.md`.
5. Submits a GitHub review with inline comments on validated changed lines. The reviewer selects lines from `context/inline_lines.json`. The publisher independently checks each selection against the captured patches. Review comments and summaries use Simplified Chinese. Code identifiers, paths and commands retain their original spelling. The review shows counts and a short verdict. Expand the details for unplaced findings, evidence gaps or an unusually long verdict.
6. Adds a rocket reaction after successfully publishing the review. It skips publication when the PR head or base changes during the run.

If the workflow itself fails, it posts an infrastructure-failure comment. That failure is not a code-review conclusion.

## Required repository configuration

### 1. Enable GitHub Actions

In the repository settings:

```text
Settings → Actions → General
```

make sure Actions are enabled.

### 2. Add the InfiniPlan API key

Add an Actions secret named:

```text
INFINIPLAN_API_KEY
```

in:

```text
Settings → Secrets and variables → Actions → Actions secrets
```

This secret is required. The reviewer cannot start without it.

### 3. Check the Actions allowlist

If the organization or repository permits only selected actions, allow at least:

```text
actions/checkout
actions/upload-artifact
actions/download-artifact
actions/setup-node
openai/codex-action
```

No allowlist changes are needed when the repository permits all GitHub Actions.

### 3. Configure InfiniPlan Responses API settings

Add a repository variable named:

```text
INFINIPLAN_RESPONSES_ENDPOINT
```

with the full InfiniPlan Responses API URL, for example:

```text
https://infiniplan.example.com/v1/responses
```

Add another repository variable for the Codex-compatible model name:

```text
INFINIPLAN_MODEL
```

The exact value depends on the models exposed by InfiniPlan. The endpoint must implement the OpenAI-compatible Responses API; a Chat Completions-only endpoint is not sufficient for Codex. These values may be repository variables, or masked secrets if the endpoint/model configuration is private.

Optionally add a repository variable named:

```text
INFINIPLAN_EFFORT
```

to configure Codex reasoning effort. For broad compatibility, use one of `none`, `minimal`, `low`, `medium`, `high`, or `xhigh`; the selected model and InfiniPlan endpoint must also support the value. Leave the variable unset to use the workflow default, `high`.

### 4. Workflow permissions

If an organization policy caps the `GITHUB_TOKEN` at read-only access and prevents job-level write grants, grant this workflow permission to write pull-request and issue comments. The repository-wide default can otherwise remain read-only.

The repository-wide default can remain read-only. The workflow requests only the permissions needed by each job:

```text
contents: read
pull-requests: write
issues: write
checks: read
```

for context capture, and:

```text
pull-requests: write
issues: write
```

for submitting the advisory review and adding a reaction.

The setting **Allow GitHub Actions to create and approve pull requests** is not needed. The workflow submits advisory reviews with the COMMENT event and adds reactions.

## Security boundary

- The workflow, collector, publisher, prompt, and review policy come from the trusted default branch.
- Pull-request text and code are treated as untrusted review data.
- PR-controlled text is never interpolated into a shell command.
- PR files are checked out separately under `pr-head/` for reading only.
- The reviewer does not run contributor-suggested commands, repository scripts, builds, or tests.
- The InfiniPlan API key is stored only as a GitHub Actions secret and is not printed.
- Each job receives the minimum GitHub token permissions required.
- The result is advisory; the workflow never submits a request-changes review.

## Phase 1 limitations

- Inline comments require a changed line in a complete GitHub diff hunk. Findings without an anchor appear in the review body.
- New pushes do not automatically trigger another review; rerun the command when needed.
- `--recheck` performs a full review of the current head. It does not yet remember human false-positive corrections.
- REST API context cannot determine exact review-thread resolution; comments are provided as supporting context.
- A false-positive feedback loop and incremental re-reviews are planned for later phases.
