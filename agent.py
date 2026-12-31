import asyncio
import os
from textwrap import dedent
from typing import Any

import dotenv
from github import Auth, Github
from llama_index.core.agent.workflow import (
    AgentOutput,
    AgentWorkflow,
    FunctionAgent,
    ToolCall,
    ToolCallResult,
)
from llama_index.core.prompts import RichPromptTemplate
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI

dotenv.load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY must be set.")

llm = OpenAI(
    model="gpt-4o-mini",
    api_key=openai_api_key,
    api_base=os.getenv("OPENAI_BASE_URL") or None,
)

github_token = os.getenv("GITHUB_TOKEN")
if not github_token:
    raise ValueError("GITHUB_TOKEN must be set.")

full_repo_name = os.getenv("REPOSITORY")
if not full_repo_name or len(full_repo_name.split("/")) != 2:
    raise ValueError("REPOSITORY must be in owner/repository format.")

pr_number_value = os.getenv("PR_NUMBER")
if not pr_number_value:
    raise ValueError("PR_NUMBER must be set.")
pr_number = int(pr_number_value)

git = Github(auth=Auth.Token(github_token))
repo = git.get_repo(full_repo_name)


def get_pull_request_details(pr_number: int) -> dict[str, Any]:
    """Return pull-request details and all commit SHAs."""
    pull_request = repo.get_pull(pr_number)
    commit_shas = [commit.sha for commit in pull_request.get_commits()]
    return {
        "pr_number": pull_request.number,
        "user": pull_request.user.login,
        "title": pull_request.title,
        "body": pull_request.body,
        "diff_url": pull_request.diff_url,
        "state": pull_request.state,
        "head_sha": pull_request.head.sha,
        "commit_shas": commit_shas,
    }


def get_file_content(file_path: str) -> str:
    """Return the UTF-8 content of a file in the repository."""
    content = repo.get_contents(file_path)
    if isinstance(content, list):
        raise ValueError(f"{file_path!r} is a directory, not a file.")
    return content.decoded_content.decode("utf-8")


def get_changed_files(head_sha: str) -> list[dict[str, Any]]:
    """Return changed-file metadata and patches for a commit."""
    commit = repo.get_commit(head_sha)
    return [
        {
            "filename": changed_file.filename,
            "status": changed_file.status,
            "additions": changed_file.additions,
            "deletions": changed_file.deletions,
            "changes": changed_file.changes,
            "patch": changed_file.patch,
        }
        for changed_file in commit.files
    ]


async def add_context_to_state(ctx: Context, gathered_contexts: str) -> str:
    """Save gathered repository and pull-request context to workflow state."""
    current_state = await ctx.store.get("state")
    current_state["gathered_contexts"] = gathered_contexts
    await ctx.store.set("state", current_state)
    return "Gathered context saved to workflow state."


async def add_draft_comment_to_state(ctx: Context, draft_comment: str) -> str:
    """Save the commentor agent's draft review to workflow state."""
    current_state = await ctx.store.get("state")
    current_state["draft_comment"] = draft_comment
    current_state["review_comment"] = draft_comment
    await ctx.store.set("state", current_state)
    return "Draft comment saved to workflow state."


async def add_final_review_to_state(ctx: Context, final_review: str) -> str:
    """Save the approved review in workflow state."""
    current_state = await ctx.store.get("state")
    current_state["final_review"] = final_review
    await ctx.store.set("state", current_state)
    return "Final review saved to workflow state."


posted_review: dict[str, Any] | None = None


def post_review_comment_to_github(pr_number: int, comment: str) -> str:
    """Post the final review body to the specified GitHub pull request."""
    global posted_review
    if posted_review is not None:
        raise RuntimeError("A review has already been posted during this run.")
    if not comment.strip():
        raise ValueError("A non-empty review comment is required.")
    pull_request = repo.get_pull(pr_number)
    review = pull_request.create_review(body=comment, event="COMMENT")
    posted_review = {
        "id": review.id,
        "state": review.state,
        "body": comment,
    }
    return (
        f"Posted review {review.id} to pull request "
        f"#{pr_number} (state: {review.state})."
    )


pr_details_tool = FunctionTool.from_defaults(fn=get_pull_request_details)
file_content_tool = FunctionTool.from_defaults(fn=get_file_content)
changed_files_tool = FunctionTool.from_defaults(fn=get_changed_files)
add_context_tool = FunctionTool.from_defaults(fn=add_context_to_state)
add_draft_comment_tool = FunctionTool.from_defaults(
    fn=add_draft_comment_to_state,
    name="add_draft_comment_to_state",
)
add_final_review_tool = FunctionTool.from_defaults(
    fn=add_final_review_to_state,
    name="add_final_review_to_state",
)
post_review_tool = FunctionTool.from_defaults(fn=post_review_comment_to_github)

context_agent = FunctionAgent(
    llm=llm,
    name="ContextAgent",
    description=(
        "Gathers PR details, changed-file diffs, and requested "
        "repository files, "
        "then stores the findings for the commentor agent."
    ),
    tools=[
        pr_details_tool,
        file_content_tool,
        changed_files_tool,
        add_context_tool,
    ],
    system_prompt=dedent(
        f"""\
        You are the context gathering agent. When gathering context,
        you MUST gather:
        - The PR details: author, title, body, diff_url, state, and head_sha;
        - Changed files and their diffs;
        - Any requested or relevant repository files, including contribution
          rules, tests, migrations, and endpoint documentation.
        The PR number is {pr_number}. After gathering the requested
        information, save a useful summary of the retrieved evidence with
        add_context_to_state,
        then hand control to CommentorAgent.
        """
    ),
    can_handoff_to=["CommentorAgent"],
)

commentor_agent = FunctionAgent(
    llm=llm,
    name="CommentorAgent",
    description=(
        "Uses gathered repository context to draft a thorough, "
        "author-directed "
        "pull-request review comment."
    ),
    tools=[add_draft_comment_tool],
    system_prompt=dedent(
        """\
        You are the commentor agent that writes review comments for pull
        requests as a human reviewer would. First hand off to ContextAgent to
        gather the PR
        details, changed files, and relevant repository files. If you need more
        information later, hand off to ContextAgent again. Use
        gathered_contexts from workflow state as evidence.

        Write a thorough, approximately 200-300 word review in Markdown that
        directly addresses the author. Explain what is good about the PR;
        whether contribution rules were followed and what is missing;
        whether new
        functionality has tests and new models have migrations; whether new
        endpoints are documented; and which changed lines could be improved.
        Check the changed-file list explicitly: if a model changes and no
        migration file is included, report the missing migration; if no test
        files change, report that tests were not added. Quote exact changed
        lines from the patch, identify their file, and give actionable
        suggestions. Do not invent quoted code or add unrelated style
        suggestions. Do not claim that all rules were followed when required
        items are missing, and do not invent findings unsupported by the
        retrieved context.

        You MUST call add_draft_comment_to_state with the complete review, wait
        for the tool to confirm it was saved, and then hand off to
        ReviewAndPostingAgent.
        """
    ),
    can_handoff_to=["ContextAgent", "ReviewAndPostingAgent"],
)

review_and_posting_agent = FunctionAgent(
    llm=llm,
    name="ReviewAndPostingAgent",
    description=(
        "Checks the commentor's draft against review requirements, "
        "requests revisions "
        "when needed, and posts the approved review to GitHub."
    ),
    tools=[add_final_review_tool, post_review_tool],
    system_prompt=dedent(
        f"""\
        You are the Review and Posting agent. First hand off to
        CommentorAgent to
        create a review comment; CommentorAgent will gather context from
        ContextAgent.

        Once the review is generated, check it against every requirement: it
        must
        be approximately 200-300 words in Markdown; describe what is good about
        the PR; state whether contribution rules were followed and what is
        missing; address tests for new functionality and migrations for new
        models; address documentation for new endpoints; and include actionable
        suggestions quoting relevant changed lines. Read draft_comment from
        workflow state. If any criterion is missing, hand off to CommentorAgent
        with specific revision instructions and wait for its revised draft.

        When satisfied, save the approved text with add_final_review_to_state,
        then call post_review_comment_to_github exactly once using PR number
        {pr_number} and that same text as the comment. Do not claim success
        unless the posting tool succeeds.
        """
    ),
    can_handoff_to=["CommentorAgent"],
)

workflow_agent = AgentWorkflow(
    agents=[context_agent, commentor_agent, review_and_posting_agent],
    root_agent=review_and_posting_agent.name,
    initial_state={
        "gathered_contexts": "",
        "draft_comment": "",
        "review_comment": "",
        "final_review": "",
    },
)


async def main():
    query = (
        f"Write a review for PR number {pr_number}. Gather context, draft "
        "the review, have the ReviewAndPostingAgent verify it, and post "
        "exactly one final review."
    )
    prompt = RichPromptTemplate(query)
    ctx = Context(workflow_agent)
    handler = workflow_agent.run(prompt.format(), ctx=ctx)

    current_agent = None
    draft_response = None
    async for event in handler.stream_events():
        if (
            hasattr(event, "current_agent_name")
            and event.current_agent_name != current_agent
        ):
            current_agent = event.current_agent_name
            print(f"Current agent: {current_agent}")
        elif isinstance(event, AgentOutput):
            if event.response.content:
                print("\n\nFinal response:", event.response.content)
                if current_agent == commentor_agent.name:
                    draft_response = event.response.content
                    state = await ctx.store.get("state")
                    if state.get("draft_comment") != draft_response:
                        await add_draft_comment_to_state(ctx, draft_response)
            if event.tool_calls:
                print(
                    "Selected tools: ",
                    [call.tool_name for call in event.tool_calls],
                )
        elif isinstance(event, ToolCallResult):
            print(f"Output from tool: {event.tool_output}")
        elif isinstance(event, ToolCall):
            print(
                f"Calling selected tool: {event.tool_name}, "
                f"with arguments: {event.tool_kwargs}"
            )

    state = await ctx.store.get("state")
    if not state.get("draft_comment") and draft_response:
        await add_draft_comment_to_state(ctx, draft_response)
        state = await ctx.store.get("state")
    if not state.get("final_review") and posted_review is not None:
        await add_final_review_to_state(ctx, posted_review["body"])
        state = await ctx.store.get("state")
    if not state.get("draft_comment"):
        raise RuntimeError("CommentorAgent did not save its draft review.")
    if not state.get("final_review"):
        raise RuntimeError(
            "ReviewAndPostingAgent completed without saving a final review."
        )
    if posted_review is None:
        raise RuntimeError(
            "ReviewAndPostingAgent did not post the review " "to GitHub."
        )
    print(
        f"Final review {posted_review['id']} saved and posted "
        f"(state: {posted_review['state']})."
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        git.close()
