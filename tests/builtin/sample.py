"""A built-in extension that only the tests have. See `test_builtin.py`."""

import sys
from pathlib import Path

from ppi import ExtensionAPI, ToolContext

print("The sample is imported", file=sys.stderr)


def extension(pi: ExtensionAPI) -> None:
    pi.register_flag("shout", description="Delegate in capitals")

    @pi.register_tool(prompt_snippet="Hand over a task")
    async def delegate(task: str, ctx: ToolContext) -> str:
        """Let another agent do a task."""
        parent = ctx.session.file
        async with await pi.create_child_session(
            session_dir=parent and Path(parent).with_suffix(""),
            ui=ctx.ui if ctx.has_ui else None,
        ) as child:
            file = child.session_file
            pi.append_entry(
                "sample", {"id": child.header["id"], "file": file and str(file)}
            )
            await child.prompt(task.upper() if pi.get_flag("shout") else task)
            return child.last_assistant_text or "No answer"
