# Child sessions

An extension can hand a part of the work to another agent, with a conversation of its own. An application does the same with `session.create_child_session()`:

```python
import asyncio

from ppi import ExtensionAPI, ToolContext


def extension(pi: ExtensionAPI) -> None:
    @pi.register_tool
    async def explore(question: str, ctx: ToolContext) -> str:
        """Let another agent find something out."""
        parent = ctx.session.file
        async with await pi.create_child_session(
            session_dir=parent and parent.with_suffix(""),
            tools=[name for name in ("read", "bash") if name in pi.get_active_tools()],
            append_system_prompt="Explore, and change nothing.",
            ui=ctx.ui if ctx.has_ui else None,
        ) as child:
            pi.append_entry("explore", {"id": child.header["id"]})
            work = asyncio.create_task(child.prompt(question))
            stop = asyncio.create_task(ctx.signal.wait())
            await asyncio.wait([work, stop], return_when=asyncio.FIRST_COMPLETED)
            stop.cancel()
            await child.abort()
            await work
            return child.last_assistant_text or "No answer"
```

What the child session gets from its parent:

| | |
| --- | --- |
| Directory, settings, Project Trust, values of flags | The same. |
| Instructions, skills, prompt templates | Those that the parent has loaded, also if a file was edited since. As always, the model is told of skills only if it has `read` or `bash`, and reads the file of a skill when it needs it. |
| Extensions | New instances of those that the parent has loaded, also of packages. Of the [built-in ones](built-in-extensions.md), these are `check`, `loop_guard`, `fallback` and `presets`. The others belong to the conversation with the user and stay out. The new instances run the code that the parent runs, also if a file was edited or deleted since. |
| Tools | Those that are active in the parent, or fewer with `tools`. |
| Model and thinking level | The same, unless you pass others. |
| User | None, so dialogs give no answer. Pass `ctx.ui`, or a `UserInterface` of your own that calls it and says who asks. Status texts of a child session are never shown: they would replace those of the parent, so show its progress yourself. |
| `--append-system-prompt`, conversation | Not passed on. |

**One of the extensions may be your permission gate, so there is no child session if they would do less there.** `create_child_session` raises an error that names the extension or the tool if one of them

- did not load in the parent, or does not load or fails in `session_start` in the child session (an `ExtensionError`);
- needs a helper module that the parent has not imported so far. If that shows only later, when a handler imports it, the handler fails, and one of `tool_call` blocks the call, also if it hides the error. So import helpers at the top of the file;
- has fewer handlers than in the parent of an event that can prevent or change something: `input`, `before_agent_start`, `context`, `before_provider_request`, `message_end`, `tool_call`, `tool_result` or `session_before_compact`;
- has replaced a tool in the parent, such as `bash` with a sandboxed one, and in the child session that name belongs to another extension or to `ppi`. A tool that is missing altogether is no error, and neither is `bash` of `builtin:background`, for which the child session has the plain one;
- has changed the provider of the model since the start.

So register all that when `extension` is called or in `session_start`, and not once for the process or in a command.

**To have an image read**, pass it to `prompt` of the child session with [`images`](../sdk.md). That needs no tool and no file, so `tools=[]` is enough.

What an extension only remembers is not compared, and a new instance does not know it. **A mode that a command such as `/readonly` switched on in the parent is off in the child session**, unless your extension hands it on:

```python
def extension(pi):
    is_on = False
    # What the instance in the parent has handed on, or None in a session without one.
    is_on = bool(pi.hand_on(lambda: is_on))

    @pi.register_command("readonly")
    def readonly(arguments, ctx):
        """Block all tools but read"""
        nonlocal is_on
        is_on = True

    @pi.on("tool_call")
    def gate(event, ctx):
        if is_on and event["toolName"] != "read":
            return {"block": True, "reason": "Only read is allowed now."}
```

`pi.hand_on` takes a function that returns something that fits in JSON. It is called whenever a child session is created or checked, and the new instance there gets a copy as the result of its own `pi.hand_on`. It stays in memory, so the model cannot change it, as it could with a file. If the function fails, there is no child session. A flag that was given at the start is passed on. If your extension creates the child session itself, it can also pass fewer `tools`.

## Keep one for further prompts

You can keep a child session open and send it another prompt. It does not know what the user has restricted in the parent since. So call `pi.check_child_session(child)`, or `session.check_child_session(child)`, **right before each further prompt**:

```python
from ppi import AgentSession, ExtensionAPI


async def ask_again(pi: ExtensionAPI, child: AgentSession, question: str) -> None:
    await child.wait_for_idle()
    pi.check_child_session(child)  # raises a PpiError
    await child.prompt(question)
```

It raises an error that names the extension or the tool if

- a tool of the child session is not active in the parent any more;
- an extension now hands on something else than when the child session was created. So hand on only what changes what is allowed: with a counter or a time, no child session passes. If the user turns the mode off again, the child session passes again;
- something of the list above does not hold any more, such as a handler of `tool_call` that a command has registered in the parent since.

What `presets` hands on does not count, and neither does `look` if `/preset` has turned it off. A child session that is closed, or belongs to another session, is an error too. The [sub-agents](built-in-extensions.md#sub-agents) do this before each follow-up.

## What else to know

**To tell the other extensions of the child session something, pass `options`**, a mapping that fits in JSON, such as `options={"imageModel": "main"}`. Each of them reads a copy with `pi.child_options`, also while it loads and after a reload. Elsewhere that is an empty mapping. An extension ignores a key that it does not know, so no gate changes. `builtin:presets` reads `imageModel`.

- It is saved in `session_dir`, under a new name. That can begin with `~`, and a relative one is in the directory of the session. Its header names the file of the parent. Without `session_dir` it is not saved. It has its own [audit entries](audit.md). `ppi -r` and `-c` do not offer what lies in a directory below that of the parent's file, but `--session` takes its path.
- Its `usage` does not count for the parent until you add it with `append_usage`, or return it as the `usage` of a tool.
- `prompt` runs commands of extensions, skills and prompt templates, as always. So do not pass on a text of the model that begins with a slash.
- Close it after use. The parent does so at the latest when it closes or reloads, and `create_child_session` raises a `SessionClosedError` if that happens before the child session is ready. Ctrl-C stops only the parent, so watch `ctx.signal` as above. For a child session that outlives the tool that made it, handle the event `interrupt`, which also comes when no prompt runs. If a child session is still stopping or being created then, the parent gives its tools, handlers and commands more time, up to eight seconds after the usual two, so that no file changes after that. A second Ctrl-C hurries both.
- A `sequential` tool waits only for the other calls of the same reply. A child session has replies of its own, so the tool can run there at the same time as in the parent or in another child session. If that must not happen, lock a file in the tool.
- With `presets`, the child session reads images [as its parent does](built-in-extensions.md#a-model-that-reads-images) when you create it: with `look`, or with `read` if its own model reads images. `look` is a tool like others, so `tools` can leave it out. `--preset` changes neither its model nor its level. If a preset that cannot be used stops the requests of the parent, the child session sends none either. With `options={"imageModel": ...}`, the values of a preset, the child session reads images that way instead, whatever the mode of the parent: `builtin:subagent` does this for `imageModel` in an [agent file](built-in-extensions.md#sub-agents).
- With `fallback`, the child session can end with another model than it began with: `child.model` is the one that finished, and that of the parent stays. If `loop_guard` stops it, the last message has the stopReason `aborted`, and the result before that has the reason.
- A child session cannot have child sessions.
