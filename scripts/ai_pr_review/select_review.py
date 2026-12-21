"""Resolve manual commands and deduplicate automatic member reviews."""

import json
import os
from pathlib import Path

from collect_context import Config, _paginated, _request


def eligible(pr: dict, event: dict) -> bool:
    if pr["state"] != "open":
        return False
    if "comment" in event:
        comment = event["comment"]
        return comment["author_association"] in {
            "MEMBER",
            "OWNER",
            "COLLABORATOR",
        } and comment["body"] in {"/ai-pr-review", "/ai-pr-review --recheck"}
    return (
        event["workflow_run"]["event"] == "pull_request"
        and (
            pr["author_association"] == "MEMBER"
            or str(pr["user"].get("id")) in os.getenv("VERIFIED_MEMBER_IDS", "").split()
        )
        and pr["user"]["type"] == "User"
        and not pr["draft"]
        and pr["head"]["sha"] == event["workflow_run"]["head_sha"]
    )


def reviewed(reviews, sha: str) -> bool:
    return any(
        r["user"]["login"] == "github-actions[bot]"
        and r["commit_id"] == sha
        and (r.get("body") or "").startswith(("## AI 代码审查 ·", "## AI PR Review ·"))
        for r in reviews
    )


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    run = event.get("workflow_run")
    number = 0 if run else event["issue"]["number"]
    owner, repo = os.environ["GITHUB_REPOSITORY"].split("/")
    cfg = Config(
        owner,
        repo,
        number,
        Path("context"),
        os.environ["GITHUB_TOKEN"],
        os.environ["GITHUB_API_URL"],
    )
    if run:
        # Fork run payloads can omit pull_requests. Resolve by repository and
        # branch, then check the exact head and membership against the live PR.
        source = run.get("head_repository") or {}
        if not source.get("owner") or not run.get("head_branch"):
            return
        head = f"{source['owner']['login']}:{run['head_branch']}"
        matches = [
            pr["number"]
            for pr in _request(
                cfg,
                f"repos/{cfg.repo_slug}/pulls",
                params={"state": "open", "head": head, "per_page": 100},
            )
            if pr["head"]["sha"] == run["head_sha"]
            and (pr["head"].get("repo") or {}).get("id") == source["id"]
            and (
                not run.get("pull_requests")
                or any(ref["number"] == pr["number"] for ref in run["pull_requests"])
            )
        ]
        if len(matches) != 1:
            print("No unique open PR for this run.")
            return
        number = matches[0]
    path = f"repos/{cfg.repo_slug}/pulls/{number}"
    pr = _request(cfg, path)
    print("PR association:", pr["author_association"], "draft:", pr["draft"])
    if not eligible(pr, event):
        print("Skipped ineligible or stale event.")
        return
    sha = pr["head"]["sha"]
    if "comment" in event:
        cid = event["comment"]["id"]
        _request(
            cfg,
            f"repos/{cfg.repo_slug}/issues/comments/{cid}/reactions",
            payload={"content": "eyes"},
        )
    elif reviewed(_paginated(cfg, path + "/reviews"), sha):
        print("Skipped an automatically triggered duplicate review.")
        return
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        print(f"number={number}\nhead_sha={sha}\nrun=true", file=stream)


if __name__ == "__main__":
    main()
