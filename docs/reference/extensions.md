# Extensions in detail

What the guide on [writing an extension](../extensions.md) leaves out. The docstrings of `register_tool` and `on` tell of a raw JSON Schema instead of type hints, prompt guidance, sequential tools, and what each event may change.

## Where they are found

`ppi` loads extensions in this order:

1. Those given with `-e`.
2. Those of the project, in `.ppi/extensions/` of the current directory, if you [trust](project-trust.md) it.
3. Your own, in `~/.ppi/extensions/`.
4. Those of [packages](../packages.md).
5. The [built-in](built-in-extensions.md) ones that are on.

If two register a tool with the same name, the first one wins, and the other one is told so: `on_extension_error` gets an `ExtensionError` of that extension with the event `register_tool`, which names the tool and the extension that has it. It stops nothing. The same goes for one that registers the tool later, such as in `session_start`, whichever of the two comes first in the order above; and for a built-in extension that loses, such as `background` with the `bash` of a sandbox. Each is told once per tool and extension, again after a reload, and never in a child session, whose parent has told it. An extension that replaces its own tool, or a tool of `ppi` itself, is not told: that is supported.

To add arguments to a tool of another extension, or one of `ppi`, use `extend_tool` instead of registering it again: it is described under [Acting on its own](#acting-on-its-own).

In the directories, every `name.py` and `name/__init__.py` is an extension, in the order of their names. What begins with `.` or `_` is not. A file that is found twice loads once. If a directory cannot be read, or a link leads nowhere, `ppi` stops, because that may be your permission gate.

An extension can import the modules next to its file, with `from . import helper` or `import helper`. They belong to it alone, so another one can have a `helper` too. If a library has the same name, a plain `import` gets the library.

## Reload

`/reload` loads the settings and all extensions again, with their modules, to pick up your edits, and names what it loaded. It also reads [instructions, skills and prompt templates](guidance.md) again. The conversation, the model, the values of flags and the tools that were turned off stay. The old instances get `session_shutdown` and the new ones `session_start`, both with the `reason` "reload", and all that the old ones registered is gone. End the tasks and threads that an extension starts itself in `session_shutdown`. Afterwards its actions raise an error. The code of packages and other installed libraries stays as it was until `ppi` starts again.

- It waits for nothing: during an answer, a compaction or a command it is refused.
- If the settings cannot be used, nothing changes. **If an extension does not load any more, there are no extensions at all**, and `ppi` sends nothing to the model until a `/reload` succeeds, because the missing one may be your permission gate. Ctrl-C during the reload has the same effect.
- A command of an extension can call `await ctx.reload()`, with a `ctx` of the type `CommandContext`. It should return right after that.

`/new` and `/resume` in a conversation also replace all instances, with the `reason` "new" or "resume" in both events. The values of flags stay. The new instances load before the old ones get `session_shutdown`, so open ports and files only in `session_start`. If one does not load, the user stays in the old session, and its extensions go on.

## Acting on its own

Besides the events of tools, there are those of the session, the user's input, the agent, its turns and messages, and each request to the model. An extension also acts on its own:

```python
from typing import Any

from ppi import ExtensionAPI, ExtensionContext, SessionStartEvent


def extension(pi: ExtensionAPI) -> None:
    @pi.on("session_start")
    async def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
        pi.set_active_tools(["read", "bash"])
        branch = await pi.exec("git", ["branch", "--show-current"], timeout=5)
        pi.append_entry("my-extension", {"branch": branch.stdout.strip()})
        pi.send_message(
            {
                "customType": "my-extension",
                "content": f"The branch is {branch.stdout}",
                "display": False,
            }
        )

    def stop(data: Any) -> None:
        pi.send_user_message("Sum up what you have.", deliver_as="steer")

    pi.events.on("budget:spent", stop)
```

- `send_message` adds a message that the model reads, and `send_user_message` one that it answers as if you had typed it. You see that one under the name of the extension. While the agent works, `deliver_as` says when: as a steering message, as a follow-up, or with the next prompt.
- After an interrupt, messages of extensions that still wait come with the next prompt. `clear_queue` takes back those of your extension, for example in `agent_settled`.
- `append_entry` saves data that the model does not see, under any type but `ppi.audit`. It is part of the session file, also after you continue or fork the session.
- `ctx.session.get_branch()` returns copies of all entries that lead to the present, so read your data back from it in `session_start`: it has the `type` "custom", your `customType` and the `data`. `ctx.session` also has the `id`, `file` and `name` of the session, and `ctx.model` is the model of the next request.
- `get_active_tools` and `set_active_tools` choose what the model may call. This lasts until the session closes, so do it in `session_start`. `get_all_tools` also has those that are not active, and tells which extension each one belongs to. The name of your own is `pi.name`.
- `extend_tool(name, parameters=..., description=...)` adds optional arguments to a tool, whoever registered it: `ppi`, another extension, or one that is registered later. `parameters` maps the name of each argument to its JSON Schema, and `description` comes after the description of the tool. The model gets the extended declaration and the arguments are checked against it, so a `tool_call` handler finds the new argument in `event["input"]`. The function of the tool never gets it: `ppi` takes it out after the last handler, so the tool keeps its timeouts, limits and result. The session keeps the call as the model made it. Several extensions can extend the same tool, and the order of loading does not matter. An argument that the tool, or an earlier extension, already has is not replaced, and is told like a tool that is registered twice; so is a tool that no extension has registered, once, when the first request is sent. A schema that is not valid raises at the call, as in `register_tool`.
- `get_settings` returns the settings that the session uses: yours, those of a trusted project on top, or what an application has passed. An extension can have keys of its own there.
- `exec` runs a program, which ends with the session at the latest. `events` lets extensions talk to each other, and `events.on` returns a function that stops listening.
- `ctx.compact()` has the older part of the conversation summarized. Like `session.compact()` in an application, it stops the run first, so use it in `agent_settled` and not in `turn_end`. `on_complete` and `on_error` tell how it ended. `session_before_compact` handlers can prevent any compaction, bring their own summary, or say what matters in the one `ppi` asks the model for, and `session_compact` tells that one is saved.
- A `session_before_compact` handler can return `{"customInstructions": "Copy facts with their source."}` to say what matters in the summary that `ppi` asks the model for, for any `reason`. It comes after what the user gave to `/compact` and what earlier handlers returned, which `event["customInstructions"]` holds. It counts for this compaction only, and not if a handler cancels it or brings a summary. This is not in pi. The [audit](audit.md) has it as `summary_instructed`.
- `ctx.context_usage` tells how full the context is at that moment, with `tokens`, `contextWindow` and `percent`. What is not known is None.
- `ctx.abort()` stops the run that the context belongs to, as Ctrl-C does. It works in a tool that is not `async`, too.
- `read_front_matter(path, fields)` reads a Markdown file that begins with fields between `---`, and returns these fields and the text below. A value is a text, true or false, a whole number or a list of names. An error names the file and the cause. `truncate_output(text, note)` shortens a long text as `bash` does with its output. The note says where the rest is.
- `create_bash_tool()` returns the `bash` of `ppi` itself, for an extension that registers its own: `description`, `parameters` and `prompt_snippet` are what `register_tool` takes, and `await bash.execute(arguments, ctx)` runs a command as `bash` does. No `tool_call` handler sees that call, so only pass on what the model has asked your `bash` for.
- `ctx.is_project_trusted` tells whether the user has approved the project, also with `--approve`. Check it before you use files in `.ppi` of the project. It is also false if the project has nothing that `ppi` itself would load, because then nobody was asked.
- `create_child_session` starts a [child session](child-sessions.md). `hand_on` gives what your extension remembers to its new instance there. If you keep one, call `check_child_session` before each further prompt. Its `options` can be read by every extension of the child session, as `pi.child_options`, which is empty elsewhere.
- `register_provider`, `set_model`, `append_usage` and `ctx.models` are for [models](#models-in-extensions).

## Models in extensions

An extension can add a provider, also for a protocol that `ppi` does not know, and ask models something itself:

```python
import json
from collections.abc import AsyncGenerator

import httpx

from ppi import ExtensionAPI, StreamEvent, StreamRequest, ToolContext


async def stream(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    body = await request.on_payload(
        {"model": request.model.id, "messages": request.messages}
    )
    headers = {"authorization": request.api_key}
    async with (
        httpx.AsyncClient(timeout=600) as client,
        client.stream(
            "POST", "https://acme.example.com/ask", json=body, headers=headers
        ) as response,
    ):
        if response.is_error:
            text = (await response.aread()).decode(errors="replace")
            raise httpx.HTTPStatusError(
                f"{response.status_code}: {text}",
                request=response.request,
                response=response,
            )
        async for line in response.aiter_lines():
            yield {"type": "text_delta", "delta": json.loads(line)["text"]}
    yield {"type": "usage", "usage": {"input": 1000, "output": 20}}
    yield {"type": "done", "reason": "stop"}


def extension(pi: ExtensionAPI) -> None:
    pi.register_provider(
        "acme",
        {
            "api": "acme-chat",
            "apiKey": "$ACME_KEY",
            "models": [
                {
                    "id": "one",
                    "contextWindow": 128000,
                    "cost": {"input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0},
                }
            ],
        },
        stream_simple=stream,
    )

    @pi.register_tool
    async def second_opinion(question: str, ctx: ToolContext) -> str:
        """Ask another model."""
        answer = await ctx.models.complete("anthropic/claude-haiku-5-5", question)
        pi.append_usage(
            {
                "kind": "second-opinion",
                "provider": answer["provider"],
                "model": answer["model"],
                "usage": answer["usage"],
            }
        )
        if answer["stopReason"] in ("error", "aborted"):
            raise RuntimeError(answer.get("errorMessage", ""))
        return "".join(b["text"] for b in answer["content"] if b["type"] == "text")
```

- The config of `register_provider` has the fields of a provider in the settings. Leave `stream_simple` out if the service speaks a known protocol: then `api` can also be `anthropic-messages`. What you leave out of a provider that is built in or in the settings stays as it is, also the key: with only a `baseUrl`, the new address gets it. `models` replaces all its models. If two extensions register a name, the last one counts.
- Register while the extension loads, so that `--model`, the default model and a continued session find the models. To continue a session without the extension, choose another model.
- `stream_simple` yields the events of `StreamEvent`, and `done` last. Report `usage` as soon as you know it, because an answer that is interrupted keeps what was reported. To fail, raise an exception: its text, or the status of an `httpx.HTTPStatusError`, decides whether the request is sent again. An answer with neither text nor a tool call counts as complete here, unlike that of other providers, so raise an exception if your service sent nothing useful. The session keeps the text without the key, so let it hold what the server said. If nothing comes for ten minutes, the request fails. On Ctrl-C the function is cancelled, and has a tenth of a second to clean up.
- `ctx.models` finds models, and `complete` asks one. Neither the question nor the answer becomes part of the conversation, and handlers of `context` and `before_provider_request` do not see them. A failure is not raised or tried again: look at the `stopReason`.
- What a model gets can hold images, each as an `ImageContent` beside the texts: in the result of a tool or a `tool_result` handler, in a custom message, and in the messages of `complete`. See [Images](#images).
- `append_usage` adds to the usage of the session what its messages do not show. Do not also return it as the `usage` of a tool.
- `set_model` switches the model from the next request on.
- `get_thinking_level` returns the level of thinking that the next request asks for, and `set_thinking_level` changes it, as `set_model` does for the model. A level that the model does not have becomes the one that `--thinking` would give it, and what you chose counts again for a model that gets it later. A request that runs keeps its level. A model with `"reasoning": false` in the settings cannot be asked to think, and only gets `off`.

## Images

An image is a block in a `content`, before, after or without a text: `{"type": "image", "data": base64.b64encode(file).decode(), "mimeType": "image/png"}`.

- PNG, JPEG, GIF and WebP are accepted. `data` is base64 without the start of a `data:` URL. Anything else is an error, because the provider would refuse every later request of the conversation.
- `ppi` does not make an image smaller. If it is too large for the provider, the request fails, and so does every later one that has it.
- Only a model with `"image"` in its `input` gets them, as [the settings](running.md#models) say. `ctx.models.find(name).input` tells. Any other gets a note instead, in that request only.
- `AgentSession.prompt(text, images=[...])` sends images with a [message of the user](../sdk.md), also in a child session.
- The `input` and `before_agent_start` events have `images` if there are any. An `input` handler can change the text, and the images stay. To change or remove them, return another message from `message_end`. `clear_queue()` returns only the texts, so the images of these messages are gone.
- Until the provider has counted an image, it counts one token for each 28x28 pixels in the size of the context, and at most 1,200. If its size cannot be read, it counts 1,200. A summary of the conversation is made from the texts alone.
- The terminal shows only that there is an image, as `[image: image/png]`. `/trace` shows the image itself. The session file and `--mode json` hold its data.
- A content that you get can hold an image now, so look at the `type` of a block before you read its `text`.

## Inputs of the built-in tools

What a `tool_call` handler finds in `event["input"]`:

| Tool | Input |
| --- | --- |
| `read` | `path`, optionally `offset` with the first line, counted from 1, and `limit` with the number of lines |
| `bash` | `command`, optionally `timeout` in seconds |
| `edit` | `path`, and `edits` with a list of objects that have `oldText` and `newText` |
| `write` | `path`, `content` |

With [`builtin:background`](built-in-extensions.md#background-jobs), `bash` can also have `background`, which is true for a command that runs on as a job.

A `path` is as the model wrote it: absolute, starting with `~/`, or relative to `ctx.cwd`, also with `..` in it.

## Commands, flags and dialogs

- `notify` and `set_status` do not wait for the user. A status stays in view until you set it to `None`.
- If there is no user, as with `ppi -p` and `--mode json`, a status is not shown. Every `notify` of a command goes to stderr, and of handlers and tools only a `"warning"` or an `"error"`.
- `ctx.has_ui` tells whether a user is present, for example to give another reason.
- Say in the question what it is about, for example with the whole command: other output waits while a dialog is open. One is open at a time, and the others wait for their turn. Keys count as the answer only once the user has stopped typing for half a second, and until then they go into the draft of the message. Use `asyncio.timeout()` to stop waiting.
- A command gets the rest of the line as one string. It runs at once, also while the agent works, and Ctrl-C stops it. The name ends at the first space, and a text that does not begin with the name of a command goes to the model. If extensions use the same name, all their commands stay, as `/push:1` and `/push:2`. In a conversation, `/help`, `/reload` and the other commands of `ppi` win over one of the same name, and `ppi` says so.
- A command can offer what may follow its name, with `completions`. The function gets what is typed there so far, and returns a list of texts, or a dict with a description for each:

  ```python
  def branches(typed: str) -> dict[str, str]:
      found = {"dev": "For you", "main": "For all"}
      return {name: found[name] for name in found if name.startswith(typed)}

  @pi.register_command("push", completions=branches)
  ```

  The terminal shows them all in a menu, so the function chooses what fits. The chosen text replaces everything after the name. If there is none, Tab completes a path as elsewhere.
- `completions` is called at every key. One that is not `async` runs on the event loop and holds up the whole terminal, so it must be quick: use an `async` one for what takes time, with `asyncio.to_thread` to read many files. Typing goes on meanwhile, and the call is cancelled when more is typed. An error, also for a result that is not made of texts, is reported once until the next `/reload`. An application gets the texts with `await session.complete_command("push", "de")`.
- In a conversation, a text whose first word looks like a command, and is none, is not sent: the user is told and the text stays in the editor. The start of a name is enough, as `/q` for `/quit`. A space in front sends it as a message. `prompt()` and `ppi -p` send any text, as before.
- `ppi -p "/push dev"` runs a command as well, and then waits for the agent if the command started it. A command fails by raising an exception, and the exit status is then 1.
- Flags are read once all extensions have loaded, so their values are there from `session_start` on. `ppi --help`, together with your `-e` options, lists them. A flag that no extension has is an error. Write a value that begins with a dash as `--remote=-x`: in `--remote -e.py`, `ppi` takes `-e.py` for its own option and runs that file, because it does not know the flag before the extensions have loaded. A session does not remember them.

## Requests and changes

- When a request is sent again after a brief failure, extensions see another `agent_start`, with its `context` and `before_provider_request`, but no second `input` or `before_agent_start`. `agent_settled` comes once, at the very end of the agent's work. It has `isOutage` if the last request, or the summary that it needed to fit, failed for now and no retry is left, but not after a wrong key or a refused request. The one exception is an abort after which the handlers of `turn_end` and `agent_end` use up the two seconds that all of them have.
- What `context` and `before_provider_request` handlers change goes only into the request. What `message_end` returns takes the place of the message, in the session as well. The terminal has shown the text of an answer by then.
- What `context` handlers take out or add counts for the room that the output gets, and for whether the conversation is compacted first. In a session that was continued, `ppi` does not know what they took out before, so this begins with the second request. When the conversation looks too long, `ppi` calls them once more to see what they would send, before it compacts. That call sends nothing and records no `context_changed`, so a handler must not count its calls. What `before_provider_request` changes does not count.
- A `tool_call` handler sees the input with the changes of the extensions that were [loaded before its own](#where-they-are-found). A later one can still change it, and a gate is not asked again, so load the gate last. To be sure of what runs, let the gate replace the tool itself. The screen and the [audit](audit.md) show the input that really ran.
- A gate sees the default values of a typed tool, but not those that JSON cannot hold, a `default_factory`, the defaults inside of a nested model, or what a tool with a raw JSON Schema does about missing arguments.

## When an extension fails

- `ppi` stops before it asks the model if an extension does not load. [An application decides that itself](../sdk.md#give-the-model-your-own-functions).
- An extension that fails later is reported, and the agent goes on.
- A `tool_call` handler that fails blocks the call.
- A tool reports a failure by raising an exception, whose text the model then gets, or by returning a `ToolResult` with `"isError": True`, which keeps its `details` and `usage`.
- A `tool_result` handler that fails or is interrupted lets the original result through, so do not count on one to keep secrets from the model.

## Stopping

- On Ctrl-C, `ctx.signal` is set first. Two seconds later, the tools and handlers that still run are cancelled, and those that have yet to come share a tenth of a second.
- An `async` handler or tool that catches `asyncio.CancelledError` and goes on is left behind. `ppi` still ends, but a program that uses the SDK does not: `asyncio.run` waits for every task, so end when you are cancelled.
- What an extension does in the background belongs to no run, and has no `ctx.signal`. It learns of Ctrl-C with the event `interrupt`. In a conversation without a run, Ctrl-C only sends it while a child session works.
- When `ppi` ends, also after Ctrl-C or SIGTERM, all `session_shutdown` handlers together get two seconds. After that `ppi` exits at once, whatever threads and tasks extensions have left, and without `atexit` functions. Only a change that the built-in `edit` or `write` has begun is finished first. No other tool starts after the signal.
- Do not await `abort()` or `close()` of the session in a tool or a handler, because they wait for it to end. Use `ctx.abort()`, which returns at once.
- A handler that does not return and is not `async`, such as one with an endless loop, blocks all of `ppi`. In a conversation, Ctrl-C does not reach it then, because the terminal only passes keys on. Send SIGTERM twice from another terminal.

## Contexts, actions and output

- Only ppi creates `ExtensionContext`, `CommandContext` and `ToolContext`, and later versions may add fields to them.
- The actions of an extension work only on the event loop, and only until the session has closed.
- Handlers and tools run in tasks of their own, so a context variable that a gate sets does not reach the tool.
- What an extension or a program that it starts prints goes to stderr, so that stdout holds only the answer. In a conversation it is shown above the prompt, and reading from stdin gives them nothing. If it comes faster than the terminal can show it, `ppi` drops the oldest lines and says how many.
- An extension can start the agent in `session_start`. `ppi` lets it finish before it sends your prompt.
