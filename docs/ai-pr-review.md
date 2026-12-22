# AI PR Review

Set `AI_REVIEW_AUTO_ENABLED=true` to request a review when a non-draft PR opens or a draft becomes ready for review. The trusted workflow checks the PR author's current GitHub association, even when someone else marks the PR ready.

| GitHub association | Automatic review of the author's PR | Manual commands by the commenter |
| --- | --- | --- |
| `OWNER`, `MEMBER`, `COLLABORATOR` | Yes | Yes |
| `CONTRIBUTOR` | Yes | No |
| `FIRST_TIMER`, `FIRST_TIME_CONTRIBUTOR`, `NONE`, or unknown | No | No |

Returning external contributors are eligible for automatic review. A push alone does not trigger a review. Automatic runs skip bots and previously reviewed PR heads. Authorized manual commands remain available on drafts and bypass deduplication. Reviews follow `REVIEW.md` and are advisory.

To pause automatic reviews, set `AI_REVIEW_AUTO_ENABLED=false`. This leaves the manual commands available.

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

1. For manual commands, adds an `eyes` reaction to the triggering comment.
2. Collects PR metadata, changed files, the diff, commits, issue comments, review comments, reviews, and check summaries through the GitHub REST API.
3. Stores an immutable context artifact and records the PR head SHA observed at trigger time.
4. Runs a read-only Codex review using the trusted review policy from the repository default branch and `REVIEW.md`.
5. Submits a GitHub review with inline comments on validated changed lines. The reviewer selects lines from `context/inline_lines.json`. The publisher independently checks each selection against the captured patches. Review comments and summaries use Simplified Chinese. Code identifiers, paths and commands retain their original spelling. The review shows counts and a short verdict. Expand the details for unplaced findings, evidence gaps or an unusually long verdict.
6. For manual commands, adds a rocket reaction after successfully publishing the review. It skips publication when the PR head or base changes during the run.

Reactions are optional. If GitHub rejects a reaction, the workflow logs a warning and continues. A missing reaction alone does not indicate a failed review.

An authorized manual command can report a capture failure using the PR number from the event, even before capture outputs are available. Automatic runs report failures only after eligibility is confirmed. Infrastructure failures do not indicate a review verdict.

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

Configure two model IDs and their reasoning efforts as repository variables. Both use the same Responses endpoint and API key.

| Attempt | Model | Effort |
| --- | --- | --- |
| Primary | `INFINIPLAN_MODEL` | `INFINIPLAN_EFFORT` |
| Fallback | `INFINIPLAN_FALLBACK_MODEL` | `INFINIPLAN_FALLBACK_EFFORT` |

The primary and fallback run in separate read-only jobs. The primary Codex step has 25 minutes. The fallback retains a 60-minute limit for larger reviews. A failed model step or missing/invalid review JSON triggers one fallback attempt. A valid review with zero findings is a success. Capture, checkout, artifact and publication errors do not initiate a second review. A separate job publishes one validated result and identifies the configured model.

### 4. Workflow permissions

If an organization policy caps the `GITHUB_TOKEN` at read-only access and prevents job-level write grants, grant this workflow permission to write pull-request and issue comments. The repository-wide default can otherwise remain read-only.

The repository-wide default can remain read-only. The workflow requests only the permissions needed by each job:

```text
contents: read
pull-requests: write
issues: write
checks: read
```

for context capture. Model jobs only need contents read access. Publication uses:

```text
contents: read
pull-requests: write
issues: write
```

for submitting the advisory review and adding a reaction.

The setting **Allow GitHub Actions to create and approve pull requests** is not needed. The workflow submits advisory reviews with the COMMENT event and adds reactions.

## Security boundary

A permissions-free pull request workflow signals the default branch through `workflow_run`. The reviewer reads no artifacts or scripts from that run. It resolves the open PR from GitHub metadata and rechecks the author association, draft status and SHA before capture.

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
