# ppi

A small coding agent for the terminal, written in Python: a port of pi's concepts, built to be extended through Python extensions and packages. It is at an early stage: you talk to a model that can read, edit and write files and run shell commands, and it loads extensions, skills and prompt templates, also from packages.

```sh
uv sync
export ANTHROPIC_API_KEY=...
uv run ppi
uv run ppi -p "Which tests does this project have?"
```

`ppi` alone opens a conversation in the terminal, and `ppi -p` answers one prompt and exits. In a conversation, `/help` lists the commands and keys, also those of extensions, skills and prompt templates, and `/compact` summarizes its older part, with what you write after it as instructions. While the agent works, Enter sends a message that steers it, and Alt-Enter one that waits until it is done. Ctrl-C stops the agent and gives you back what it has not been sent yet. Of tool output you see the last five lines: the session holds all that the model got.

The default model is Claude Opus 5.6. Choose another one with `--model provider/model`, or in `~/.ppi/settings.json`, where you can also add any endpoint that speaks OpenAI's chat completions API:

```json
{
  "defaultProvider": "ollama",
  "defaultModel": "qwen3-coder",
  "providers": {
    "ollama": {
      "baseUrl": "http://localhost:11434/v1",
      "models": [
        {
          "id": "qwen3-coder",
          "contextWindow": 32768,
          "maxTokens": 8192,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    },
    "my-service": { "baseUrl": "https://llm.example.com/v1", "apiKey": "$MY_SERVICE_KEY" }
  }
}
```

- `anthropic` and `openai` are built in. They read their keys from `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`.
- `openai` uses OpenAI's Responses API, and every other provider chat completions. `"api": "openai-responses"` or `"api": "openai-completions"` in a provider chooses the other one. OpenAI is asked to store nothing.
- `apiKey` names the environment variable that holds the key. Keys are never stored in the file. Leave it out if the endpoint needs none.
- An entry in `models` adds a model, or changes the given fields of a built-in one. `cost` is in USD per million tokens. If the prices of a model are not known, `ppi` warns and records a cost of zero.

`--thinking` takes `off`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. The session records the level, and goes on with it when you continue it. If a model of the built-in list does not have the level, `ppi` says so and uses the next higher one. The default is `medium`, but a model that is not in the list is asked to think only if you choose a level, because many servers refuse to be asked.

With `-p`, input that is piped to `ppi` comes before the prompt, as in pi, or is the prompt: `git diff | ppi -p "Review this"`. `ppi` waits for its end, so add `< /dev/null` in a shell loop or if the program that starts `ppi` leaves stdin open. In a conversation, `/model NAME` changes the model, and `/model` shows it.

`--usage` shows the tokens and cost after the answer, or when you leave a conversation. A project can have settings of its own, once you [trust](#project-trust) it. `packages` lists the installed [packages](#packages), and `extensions` the [built-in extensions](#built-in-extensions) that are on.

As in pi, nothing asks before a command runs or a file changes: the model can do whatever your user account can. A process that a command leaves in the background, such as a server, keeps running when the command ends, and also when `ppi` does: stop it yourself, or ask the model to. A command that times out or is interrupted is killed with everything it started. Output that is too long for the model is saved in full to a `ppi-bash-*.log` file in the temporary directory, which only you can read.

Every conversation is saved as a session in `~/.ppi/sessions/`, in pi's own file format, so pi can open a copy of it. A session can contain secrets: it holds everything you and the model wrote, what the tools returned, and what you answered to extensions. Commands of `bash` see your environment, so one like `env` puts your API keys into the session. It also tells what extensions changed: see [Audit](#audit). Only your user account can read the files. Use `--no-session` to save nothing.

- `ppi -c` continues the latest session of the current directory. `-r` lets you choose one, and `--session` takes a path or the start of an ID. `-n` gives a session a name.
- `--fork` takes a path or an ID, lets you choose one of your messages, and goes on from before it in a new session. You can also choose the whole session. The old one stays as it is.
- `--import` copies a session of pi, and continues the copy. `ppi` never writes to pi's own files.

A session works in the directory it was started in, also when you continue it from another one. A fork moves to the current directory. Only one process can have a session open.

If the provider is overloaded, limits the rate or drops the connection, the request is sent again after 2, 4 and 8 seconds, as in pi. What went wrong is shown on stderr. Text of an answer that broke off stays on stdout, and stderr says that it is incomplete. The session keeps every attempt, but the model does not see the failed ones. A wrong key, a refused request and an empty account are not tried again. A `retry-after` header is not read.

A long conversation is compacted, as in pi: the model writes a summary of the older part, and gets that instead from then on, followed by about the last 20,000 tokens word for word. This happens when less than 16,384 tokens of the context are left, or half of it for a small model, if its `contextWindow` is known. If the provider refuses a request because the conversation is too long, or cuts an answer off before the model's own output limit, `ppi` compacts it and sends the request again, once. The session file keeps everything, and `--usage` counts the summary. As in pi, the request for the summary has what a `context` handler hides from the model. If it cannot be written, the conversation goes on as it was.

Ctrl-C stops the agent, also while it waits to try again, and in a conversation you can go on typing. For a second after the agent has stopped, Ctrl-C does nothing there, so that one press too many neither clears your text nor ends `ppi`. Tools get two seconds to clean up, and the session then holds the answer so far and a result for every call, so that it can be continued. A second Ctrl-C does not wait for them. Only a change to a file that has begun gets up to five seconds more. If it hangs even then, the session says that it may still take effect. As in pi, a process that a command started in a session of its own, for example with `setsid`, is not stopped.

## Use from other programs

```sh
ppi --mode json --tools read,bash --append-system-prompt "Only report, change nothing." "Find the bug"
```

`--mode json` answers one prompt, like `-p`. The first line of stdout is the header of the session, with its `id`, and every other line one event, in pi's format: `message_end` has a whole message, and `message_update` the next piece of the text. An event can come on a line of many megabytes. Warnings and errors go to stderr. As with `-p`, the exit status is 1 if there is no complete answer. When a failed request is sent again, `agent_end` has `willRetry`, and `auto_retry_start` and `auto_retry_end` tell of it.

- `--tools` allows only the tools that it names, those of extensions as well, and `--no-tools` none. Extensions cannot turn on others. It is no sandbox: `bash` can also write files, and an extension can do anything.
- `--append-system-prompt` adds text to the system prompt, and can be repeated. It does not read files, so use `"$(cat rules.md)"` for one.

The session does not remember these two: give them again when you continue it. `create_agent_session` has the same options, and `on_event` for all that happens from the start.

It is published as `ppi-agent`, because an unrelated project owns the name `ppi` on PyPI. Contributors and coding agents should start with [AGENTS.md](AGENTS.md).

## Instructions, skills and prompt templates

What you have written for pi works without changes. Copy your own files from `~/.pi/agent/` to `~/.ppi/`, and those of a project from `.pi/` to `.ppi/`. `AGENTS.md`, `CLAUDE.md` and `.agents/skills/` stay where they are.

| What | Yours | Of a project, once you [trust](#project-trust) it |
|---|---|---|
| Instructions | `~/.ppi/AGENTS.md` | `AGENTS.md` in the current directory and all above it, **also without trust** |
| Skills | `~/.ppi/skills/`, `~/.agents/skills/` | `.ppi/skills/`, and `.agents/skills/` from the current directory up to the root of the repository |
| Prompt templates | `~/.ppi/prompts/` | `.ppi/prompts/` |

- **Instructions** are part of every request. One file of each directory counts: the first of `AGENTS.override.md`, `AGENTS.md` and `CLAUDE.md`. Yours come first, and those of the current directory last.
- **A skill** is a directory with a `SKILL.md`, which begins with its `name` and a `description` of when to use it. The model is told only these two and the path, and reads the file when a task calls for it. `/skill:name` sends the whole text at once, followed by what you write after it. With `disable-model-invocation: true` that is the only way to use it.
- **A prompt template** is a Markdown file. `review.md` becomes the command `/review`, which sends its text with your arguments in it. An argument with spaces goes in quotes.

```markdown
---
description: Review a file
argument-hint: "<file> [focus]"
---
Review $1. Focus on ${2:-correctness}.
```

`$1` is the first argument, `$@` or `$ARGUMENTS` all of them, `${@:2}` those from the second on, and `${1:-text}` has a default.

Both kinds of commands also work with `ppi -p "/review main.py"`, and in messages that you send during an answer. If names are equal, the project wins over you, and `.ppi` over `.agents`. The commands of `ppi` win over those of extensions, and these over prompt templates.

The files are read when `ppi` starts. `/reload` reads them again, and the model gets what has changed with your next message. A file that cannot be used, or is larger than 1 MB, is left out, and `ppi` says why. The lines between the `---` are YAML of at most 64 KB. `ppi` reads `name`, `description`, `disable-model-invocation` and `argument-hint`, and skips all other fields. A text that contains a colon and a space needs quotes.

What is not as in pi:

- `.gitignore`, `.ignore` and `.fdignore` in a directory of skills are not read.
- On macOS, a file named `skill.md` counts as a `SKILL.md`.
- After `/skill:name`, a line break or a tab can also come before your text, and not only a space.
- `ppi` does not warn about a name that breaks the rules for skills, unless it has white space and so no command, or about a very long description.
- A mistake in a field that `ppi` does not read does no harm.

## Extensions

An extension is a Python file, or a directory with an `__init__.py`, that has a function named `extension`. This one adds a tool, and blocks a command:

```python
from ppi import (
    ExtensionAPI,
    ExtensionContext,
    ToolCallDecision,
    ToolCallEvent,
    ToolContext,
)


def extension(pi: ExtensionAPI) -> None:
    @pi.register_tool
    def count_words(path: str, ctx: ToolContext) -> str:
        """Count the words in a text file."""
        ctx.progress(f"Reading {path}")
        with open(f"{ctx.cwd}/{path}", encoding="utf-8") as file:
            return str(len(file.read().split()))

    @pi.on("tool_call")
    def gate(event: ToolCallEvent, ctx: ExtensionContext) -> ToolCallDecision | None:
        if event["toolName"] == "bash" and "rm -rf" in event["input"]["command"]:
            return {"block": True, "reason": "rm -rf is not allowed here."}
        return None
```

```sh
uv run ppi -e my_extension.py -p "How many words does README.md have?"
```

`register_tool` and `on` document the rest: a raw JSON Schema instead of type hints, prompt guidance, sequential tools, and what each event is for and may change. An application passes the same function to `create_agent_session(extensions=[extension])`.

### Where they are found

`ppi` loads extensions in this order:

1. Those given with `-e`.
2. Those of the project, in `.ppi/extensions/` of the current directory, if you [trust](#project-trust) it.
3. Your own, in `~/.ppi/extensions/`.
4. Those of [packages](#packages).
5. The [built-in](#built-in-extensions) ones that are on.

If two register a tool with the same name, the first one wins.

In the directories, every `name.py` and `name/__init__.py` is an extension, in the order of their names. What begins with `.` or `_` is not. A file that is found twice loads once. If a directory cannot be read, or a link leads nowhere, `ppi` stops, because that may be your permission gate.

An extension can import the modules next to its file, with `from . import helper` or `import helper`. They belong to it alone, so another one can have a `helper` too. If a library has the same name, a plain `import` gets the library.

`/reload` loads the settings and all extensions again, with their modules, to pick up your edits, and names what it loaded. It also reads [instructions, skills and prompt templates](#instructions-skills-and-prompt-templates) again. The conversation, the model, the values of flags and the tools that were turned off stay. The old instances get `session_shutdown` and the new ones `session_start`, both with the `reason` "reload", and all that the old ones registered is gone. End the tasks and threads that an extension starts itself in `session_shutdown`. Afterwards its actions raise an error. The code of packages and other installed libraries stays as it was until `ppi` starts again.

- It waits for nothing: during an answer, a compaction or a command it is refused.
- If the settings cannot be used, nothing changes. **If an extension does not load any more, there are no extensions at all**, and `ppi` sends nothing to the model until a `/reload` succeeds, because the missing one may be your permission gate. Ctrl-C during the reload has the same effect.
- A command of an extension can call `await ctx.reload()`, with a `ctx` of the type `CommandContext`. It should return right after that.

### Built-in extensions

`ppi` can bring extensions of its own. They are off, and one that is off is not even imported and adds nothing to a request. `-e builtin:NAME` turns one on for a run, and `extensions` in `~/.ppi/settings.json` for good, at the next start or `/reload`:

```json
{ "extensions": ["builtin:NAME"] }
```

They load after all others, also with `-e`, so any extension can replace their tools and commands. A name that does not exist is an error that lists the ones that do, and `ppi` does not start. The settings of a project can turn one on once you [trust](#project-trust) it, and its list replaces yours. An application passes `"builtin:NAME"` in `extensions=`, or `extensions` in `settings=`.

They use only the public API, so yours can do the same. To change one, copy its file and load the copy with `-e`.

#### todo

With `-e builtin:todo`, the model keeps a list for work with several steps. Each call of its tool `todo` replaces the whole list. An item is `pending`, `in_progress`, `blocked` or `done`. The status line shows the progress, and `/todos` the list. The session holds it, so it is the right one after you continue, fork or reload, and after a compaction the model is told what is unfinished.

The agent is reminded, with a message that you see and that the session keeps under the name `builtin:todo`:

- once for each prompt, after 12 successful calls of `bash`, `edit` or `write` without a list. One that was finished before the prompt does not count.
- twice for each prompt at most, after 12 such calls without an update of a list that is not finished.
- three times for each prompt at most, when it stops and an item is `pending` or `in_progress`. It then goes on, and `ppi -p` prints each answer. That does not happen after an interrupt, an error or an answer that ends in a question mark, and not again once such a reminder has led to no tool call.

What you send while the agent works belongs to the same prompt, and so does what an extension sends. A reminder shows at most 20 items, and the beginning of a long one. `"todoReminders": false` in the settings turns the reminders off:

```json
{ "extensions": ["builtin:todo"], "todoReminders": false }
```

#### Sub-agents

With `builtin:subagent`, the model can hand a task to a sub-agent, which works in a [session of its own](#child-sessions) and returns only its final answer. So a search through many files does not fill the conversation. A sub-agent does not know the conversation: the model has to tell it everything in the task. Several can run at once, up to four, and the rest wait.

There is one agent for all tasks, `general`. Describe others in Markdown files in `~/.ppi/agents/`, or in `.ppi/agents/` of a project that you [trust](#project-trust):

```markdown
---
name: scout
description: Finds the code for a question, and changes nothing.
tools: read, bash
model: anthropic/claude-haiku-5-5
thinking: low
---
Search widely first, then read only what matters. Answer with paths and line numbers.
```

- The model chooses by the `description`, which it gets with every request, so keep it short. The text below becomes part of the system prompt of the sub-agent. Without a `name`, that of the file counts.
- Without `tools`, `model` or `thinking`, a sub-agent has what the conversation has. `tools` can only take some away: one that is not active in the conversation is missing, and the answer says so. If none is left, the sub-agent does not start. `todo` and `subagent` are never there.
- An agent of the project wins over yours of the same name, and yours over `general`. The files are read at the start and at `/reload`. `ppi` names each one that it cannot use, and why, and goes on with the others.
- **Your permission gates hold in a sub-agent, too**, and it does not start if one of them would do less there. Their questions reach you, with the number of the sub-agent, which its line shows while it runs, and the start of its task.
- Ctrl-C stops all sub-agents with the commands that they run. What they have changed until then stays.

You see what each one does while it runs. `/agents` lists all of the session with the start of their tasks and with their files, which hold everything that they did. They lie in a directory next to the file of the session, with its name. What they cost is part of the total, and `ppi` warns you if it does not know the price of a model. If one fails, or is stopped, the model is told the cause.

### Project Trust

The extensions, settings, skills, prompt templates and [agents](#sub-agents) in the `.ppi` and `.agents` directories of a project can come from anybody who wrote to the repository. Extensions run with all the rights of your user account, `.ppi/settings.json` can send your messages and API keys to another address, and a skill can tell the model to run a program. So `ppi` reads none of these files before you approve the project. It only looks for their names, and asks when a conversation starts:

- Your answer is remembered in `~/.ppi/trust.json`, by the path of the directory without symbolic links. Another spelling of the path, as macOS allows, is the same directory. To change the answer, edit or remove the entry there. `/reload` reads it again: a no then counts at once, and without an entry the yes that you gave since the start still does. Without an answer, `ppi` starts without these files and asks again next time.
- With `ppi -p` and `--mode json` nobody is asked. A project without a decision is not trusted, and stderr names what was skipped.
- `--approve` loads the files for one run, and is not remembered.
- If `trust.json` is damaged or cannot be read, nothing is trusted.

Know what a yes covers:

- It also counts for the directories inside of the project, unless they have a decision of their own, and so for a repository that is cloned into it.
- It also counts for later changes, so look at `.ppi` and `.agents` after a `git pull`, and for whatever else is put at the same path.
- An extension can import and run any other file, and a skill can name other files for the model.

**Instructions need no yes**, as in pi: the model gets the `AGENTS.md` of any project that you start `ppi` in, so look at it first. Unlike in pi, there is one exception: if it is a link that leads out of the repository, or into its `.git`, `ppi` asks, because it could be any file of yours. This holds for each directory above, too, with the repository that it belongs to. If it belongs to none, or to one that holds your home directory, the link must not lead out of the directory itself. Links in `~/.ppi` and directly in your home directory are your own. **`ppi` does not notice a link to another file in the repository, such as an `.env` that Git ignores.** Its content is sent, so look at links in a repository that you do not trust.

Trust is no sandbox, and a no is no protection from the rest of the project: the model can still read its files and be misled by them, and run its programs. `ppi` does not import modules from the current directory, unless you tell Python to, for example with an empty entry in `PYTHONPATH`. What you name with `-e` runs without a question, wherever it is.

The settings of a project are merged with yours, and win. Lists are replaced as a whole. Its `packages` are ignored. In your home directory, `.ppi` is your own, and needs no approval.

An application chooses this itself. Without `discover`, a session loads only what it is given, and no instructions either. Each of the `resources` has a `kind`, such as "extension" or "skill", and a `path`. Show your users the `warnings` of the session, which name the files that were left out:

```python
from ppi import (
    ProjectInfo,
    create_agent_session,
    load_project_trust,
    save_project_trust,
)


async def choose(project: ProjectInfo) -> bool | None:
    decision = load_project_trust(project.path)
    if decision is None:
        decision = await my_window.ask(project.path, project.resources)
        if decision is not None:
            save_project_trust(project.path, decision)
    return decision


session = await create_agent_session(discover=True, trust_project=choose)
await session.reload()
```

### Acting on its own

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

- `send_message` adds a message that the model reads, and `send_user_message` one that it answers as if you had typed it. While the agent works, `deliver_as` says when: as a steering message, as a follow-up, or with the next prompt.
- After an interrupt, messages that still wait come with the next prompt. `clear_queue` takes back those of your extension, for example in `agent_settled`.
- `append_entry` saves data that the model does not see, under any type but `ppi.audit`. It is part of the session file, also after you continue or fork the session.
- `ctx.session.get_branch()` returns copies of all entries that lead to the present, so read your data back from it in `session_start`: it has the `type` "custom", your `customType` and the `data`. `ctx.session` also has the `id`, `file` and `name` of the session, and `ctx.model` is the model of the next request.
- `get_active_tools` and `set_active_tools` choose what the model may call. This lasts until the session closes, so do it in `session_start`. `get_all_tools` also has those that are not active, and tells which extension each one belongs to. The name of your own is `pi.name`.
- `get_settings` returns the settings that the session uses: yours, those of a trusted project on top, or what an application has passed. An extension can have keys of its own there.
- `exec` runs a program, which ends with the session at the latest. `events` lets extensions talk to each other, and `events.on` returns a function that stops listening.
- `ctx.compact()` has the older part of the conversation summarized. Like `session.compact()` in an application, it stops the run first, so use it in `agent_settled` and not in `turn_end`. `on_complete` and `on_error` tell how it ended. `session_before_compact` handlers can prevent any compaction, or bring their own summary, and `session_compact` tells that one is saved.
- `ctx.abort()` stops the run that the context belongs to, as Ctrl-C does. It works in a tool that is not `async`, too.
- `read_front_matter(path, fields)` reads a Markdown file that begins with fields between `---`, and returns these fields and the text below. An error names the file and the cause. `truncate_output(text, note)` shortens a long text as `bash` does with its output. The note says where the rest is.
- `ctx.is_project_trusted` tells whether the user has approved the project, also with `--approve`. Check it before you use files in `.ppi` of the project. It is also false if the project has nothing that `ppi` itself would load, because then nobody was asked.
- `create_child_session` starts a [child session](#child-sessions).
- `register_provider`, `set_model`, `append_usage` and `ctx.models` are for [models](#models-in-extensions).

### Models in extensions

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
- `stream_simple` yields the events of `StreamEvent`, and `done` last. Report `usage` as soon as you know it, because an answer that is interrupted keeps what was reported. To fail, raise an exception: its text, or the status of an `httpx.HTTPStatusError`, decides whether the request is sent again. The session keeps the text without the key, so let it hold what the server said. If nothing comes for ten minutes, the request fails. On Ctrl-C the function is cancelled, and has a tenth of a second to clean up.
- `ctx.models` finds models, and `complete` asks one. Neither the question nor the answer becomes part of the conversation, and handlers of `context` and `before_provider_request` do not see them. A failure is not raised or tried again: look at the `stopReason`.
- `append_usage` adds to the usage of the session what its messages do not show. Do not also return it as the `usage` of a tool.
- `set_model` switches the model from the next request on.

### Child sessions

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
| Extensions | New instances of those that the parent has loaded, also of packages, but not the built-in ones. They run the code that the parent runs, also if a file was edited or deleted since. |
| Tools | Those that are active in the parent, or fewer with `tools`. |
| Model and thinking level | The same, unless you pass others. |
| User | None, so dialogs give no answer. Pass `ctx.ui`, or a `UserInterface` of your own that calls it and says who asks. Status texts of a child session are never shown: they would replace those of the parent, so show its progress yourself. |
| `--append-system-prompt`, conversation | Not passed on. |

**One of the extensions may be your permission gate, so there is no child session if they would do less there.** `create_child_session` raises an error that names the extension or the tool if one of them

- did not load in the parent, or does not load or fails in `session_start` in the child session (an `ExtensionError`);
- needs a helper module that the parent has not imported so far. If that shows only later, when a handler imports it, the handler fails, and one of `tool_call` blocks the call, also if it hides the error. So import helpers at the top of the file;
- has fewer handlers than in the parent of an event that can prevent or change something: `input`, `before_agent_start`, `context`, `before_provider_request`, `message_end`, `tool_call`, `tool_result` or `session_before_compact`;
- has replaced a tool in the parent, such as `bash` with a sandboxed one, and in the child session that name belongs to another extension or to `ppi`. A tool that is missing altogether is no error;
- has changed the provider of the model since the start.

So register all that when `extension` is called or in `session_start`, and not once for the process or in a command.

What an extension only remembers is not compared, and a new instance does not know it. **A mode that a command such as `/readonly` switched on in the parent is off in the child session.** There is no way yet for an extension to ask which session is the parent. Until then, keep the mode in a file, by `ctx.cwd` for example, and read it in the handler. A flag that was given at the start is passed on. If your extension creates the child session itself, it can also pass fewer `tools`.

- It is saved in `session_dir`, under a new name. That can begin with `~`, and a relative one is in the directory of the session. Its header names the file of the parent. Without `session_dir` it is not saved. It has its own [audit entries](#audit). `ppi -r` and `-c` do not offer what lies in a directory below that of the parent's file, but `--session` takes its path.
- Its `usage` does not count for the parent until you add it with `append_usage`, or return it as the `usage` of a tool.
- `prompt` runs commands of extensions, skills and prompt templates, as always. So do not pass on a text of the model that begins with a slash.
- Close it after use. The parent does so at the latest when it closes or reloads, and `create_child_session` raises a `SessionClosedError` if that happens before the child session is ready. Ctrl-C stops only the parent, so watch `ctx.signal` as above. If a child session is still stopping or being created then, the parent gives its tools, handlers and commands more time, up to eight seconds after the usual two, so that no file changes after that. A second Ctrl-C hurries both.
- A `sequential` tool waits only for the other calls of the same reply. A child session has replies of its own, so the tool can run there at the same time as in the parent or in another child session. If that must not happen, lock a file in the tool.
- A child session cannot have child sessions.

### Commands, flags and dialogs

An extension can add slash commands and command-line options, and ask the user:

```python
from ppi import ExtensionAPI, ExtensionContext, ToolCallDecision, ToolCallEvent


def extension(pi: ExtensionAPI) -> None:
    pi.register_flag("allow-push", description="Let the agent push without asking")
    pi.register_flag("branch", type=str, default="main", description="Where to push")

    @pi.register_command("push")
    async def push(args: str, ctx: ExtensionContext) -> None:
        """Push the current branch."""
        result = await pi.exec("git", ["push", args or "origin"], signal=ctx.signal)
        ctx.ui.notify(result.stderr, "info" if result.code == 0 else "error")

    @pi.on("tool_call")
    async def gate(
        event: ToolCallEvent, ctx: ExtensionContext
    ) -> ToolCallDecision | None:
        if event["toolName"] != "bash" or pi.get_flag("allow-push"):
            return None
        command = event["input"]["command"]
        if "git push" not in command:
            return None
        if await ctx.ui.confirm("Let the agent push?", command) is not True:
            return {"block": True, "reason": "The user has not approved this."}
        return None
```

```sh
ppi -e push.py --branch dev
```

- `ctx.ui` has `select`, `confirm` and `input`, which wait for the user, and `notify` and `set_status`, which do not. A status stays in view until you set it to `None`. With `-p` and `--mode json`, stderr gets every `notify` of a command, and of other code only warnings and errors.
- **No answer is `None`, and is not a "no".** You get it at once if there is no user, as with `ppi -p` and `--mode json`, and also when the user closes the dialog with Ctrl-C or Escape, or the run ends. A permission gate must therefore allow a call only if `confirm` `is True`, or if `select` returned the very option that allows it. `ctx.has_ui` tells whether a user is present, for example to give another reason.
- Say in the question what it is about, for example with the whole command: other output waits while a dialog is open. One is open at a time, and the others wait for their turn. Keys count as the answer only once the user has stopped typing for half a second, and until then they go into the draft of the message. Use `asyncio.timeout()` to stop waiting. A tool that opens a dialog must be `async`.
- A command gets the rest of the line as one string. It runs at once, also while the agent works, and Ctrl-C stops it. The name ends at the first space, as in pi, and a text that does not begin with the name of a command goes to the model. If extensions use the same name, all their commands stay, as `/push:1` and `/push:2`. In a conversation, `/help`, `/reload` and the other commands of `ppi` win over one of the same name, and `ppi` says so.
- `ppi -p "/push origin"` runs a command as well, and then waits for the agent if the command started it. The exit status is 1 if the command failed.
- Flags are read once all extensions have loaded, so their values are there from `session_start` on. `ppi --help`, together with your `-e` options, lists them. A flag that no extension has is an error. Write a value that begins with a dash as `--branch=-x`: in `--branch -e.py`, `ppi` takes `-e.py` for its own option and runs that file, because it does not know the flag before the extensions have loaded. A session does not remember them.

An application answers the dialogs with a `UserInterface` of its own. What it does not override does nothing, and gives no answer:

```python
from ppi import UserInterface, create_agent_session


class Desk(UserInterface):
    async def confirm(self, title: str, message: str = "") -> bool | None:
        return await my_window.ask(f"{title}\n{message}")


session = await create_agent_session(
    extensions=["push.py"], ui=Desk(), flags={"branch": "dev"}
)
for command in session.commands:
    # The `resource` of a skill or prompt template is its file.
    print(f"/{command.name}: {command.description}")
await session.prompt("/push origin")
```

The task that shows a dialog is cancelled when the run or the session ends. Set `has_user = False` in it if nobody can answer: it then gets no dialogs, and from `notify` the same as `ppi -p`. `prompt` runs commands, so do not pass it a text that starts with a slash and that you do not trust.

### What to know

When a request is sent again after a brief failure, extensions see another `agent_start`, with its `context` and `before_provider_request`, but no second `input` or `before_agent_start`. `agent_settled` comes once, at the very end. The one exception is an abort after which the handlers of `turn_end` and `agent_end` use up the two seconds that all of them have.

What `context` and `before_provider_request` handlers change goes only into the request. What `message_end` returns takes the place of the message, in the session as well. The terminal has shown the text of an answer by then.

An extension runs with all the rights of your user account. `ppi` stops before it asks the model if one does not load. Through the SDK, such an extension is reported and left out unless you raise the error in `on_extension_error`, so do that if you rely on a permission gate. An extension can start the agent in `session_start`. `ppi` lets it finish before it sends your prompt. An application does the same with `await session.wait_for_idle()`, and `session.is_idle` tells whether it has to.

An extension that fails later is reported, and the agent goes on. A `tool_call` handler that fails blocks the call. A tool reports a failure by raising an exception, whose text the model then gets, or by returning a `ToolResult` with `"isError": True`, which keeps its `details` and `usage`. A `tool_result` handler that fails or is interrupted lets the original result through, so do not count on one to keep secrets from the model.

A `tool_call` handler sees the input with the changes of the extensions that were loaded before its own. One that comes later can still change it, and the gate is not asked again. So load a gate last: `-e` comes first, then the extensions of the project, yours, the packages and the built-in ones. What really ran is on the screen and in the [Audit](#audit).

A gate sees the default values of a typed tool, but not those that JSON cannot hold, a `default_factory`, the defaults inside of a nested model, or what a tool with a raw JSON Schema does about missing arguments.

On Ctrl-C, `ctx.signal` is set first. Two seconds later, the tools and handlers that still run are cancelled, and those that have yet to come share a tenth of a second. When `ppi` ends, also after Ctrl-C or SIGTERM, all `session_shutdown` handlers together get two seconds. After that `ppi` exits at once, whatever threads and tasks extensions have left, and without `atexit` functions. Only a change that the built-in `edit` or `write` has begun is finished first. No other tool starts after the signal. Do not await `abort()` or `close()` of the session in a tool or a handler, because they wait for it to end. Use `ctx.abort()`, which returns at once.

Only ppi creates `ExtensionContext`, `CommandContext` and `ToolContext`, and later versions may add fields to them. Keep the state of an extension inside of `extension()`, because each session and each reload calls it again. Its actions work only on the event loop, so make a tool `async` if it uses them, and only until the session has closed. Handlers and tools run in tasks of their own, so a context variable that a gate sets does not reach the tool. What an extension or a program that it starts prints goes to stderr, so that stdout holds only the answer. In a conversation it is shown above the prompt, and reading from stdin gives them nothing. If it comes faster than the terminal can show it, `ppi` drops the oldest lines and says how many.

A handler that does not return and is not `async`, such as one with an endless loop, blocks all of `ppi`. In a conversation, Ctrl-C does not reach it then, because the terminal only passes keys on. Send SIGTERM twice from another terminal.

## Audit

What the model asked for and what really happened can differ, because extensions can change almost everything. So the session file also holds entries that tell what extensions did and what you approved. They have the type `custom` and the `customType` `ppi.audit`. The model never gets them, and pi keeps them and ignores them.

The entries are in the order in which things happened. A change counts once the handler has returned, so it comes after what the handler asked you. With [jq](https://jqlang.org), you can read them from the file of a session, here `session.jsonl`:

```sh
# Everything, in order: when, what, which extension and which tool call
jq -c 'select(.type == "custom" and .customType == "ppi.audit") | [.timestamp, .data.kind, .data.extension, .data.toolCallId]' session.jsonl
# The input that really ran, where an extension had changed it
jq -c 'select(.customType == "ppi.audit" and .data.kind == "changed_input_ran") | .data | [.toolCallId, .changedBy, .input]' session.jsonl
# The calls that an extension blocked
jq -c 'select(.customType == "ppi.audit" and .data.kind == "tool_blocked") | .data | [.extension, .toolCallId, .toolName]' session.jsonl
# What extensions asked you, and what you answered
jq -c 'select(.customType == "ppi.audit" and .data.kind == "dialog") | .data | [.extension, .title, .message, .outcome, .answer]' session.jsonl
# The handlers that failed
jq -c 'select(.customType == "ppi.audit" and .data.kind == "handler_failed") | .data | [.extension, .channel // .event // .command, .error]' session.jsonl
# The code of the extensions, each time they were loaded
jq -c 'select(.customType == "ppi.audit" and .data.kind == "extensions_loaded") | .data.extensions[] | [.name, .version, .sha256]' session.jsonl
```

The `data` of each entry has a `kind`. What an extension did also has the `extension`, and what it was doing: the `event` it handled, its `command`, or the `channel` of the event bus. A handler on the event bus also has what the sender was doing. If it was about a tool call, the entry has the `toolCallId` and the `toolName`. With some providers these IDs can repeat after a compaction, so go by the order as well. If the `extension` is missing where you expect one, `ppi` could not tell who it was: that is so for a thread that an extension started.

The file starts with your first prompt, as in pi. If you open a new session, answer a command of an extension and leave, there is no file, and so no record of the answer. In a session that you continue, which extensions were loaded, also by `/reload`, and what they do when they start and end is only saved once something else is, so that looking at an old session does not change it. An answer that you give to a command is saved at once.

| `kind` | What happened | Other fields |
| --- | --- | --- |
| `extensions_loaded` | From here on, exactly these extensions were active: the session was created or continued, or a reload replaced all earlier ones. It comes before their `session_start`. | `reason` with `startup` or `reload`, `ppi` with the version, `extensions` with the `name`, `source`, `version` and `sha256` of each |
| `extensions_removed` | A reload failed or was stopped. From here on no extension was active, and so no permission gate, and `ppi` sent nothing to the model until the next `extensions_loaded`. If a reload changes nothing, because the settings cannot be used, there is no entry. | `error` with the type of the exception, `extension` if one did not load |
| `tool_input_changed` | An extension changed the input of a call. | |
| `changed_input_ran` | The call was about to run, with this input. It is saved before the tool starts. Its result tells whether it ran: an interrupt or an error, such as a full disk, can still come first. If a changed call has no such entry, it did not run. | `changedBy` with the extensions, `input` |
| `tool_blocked` | An extension blocked a call, or its handler failed, which also blocks it. The result of the call has the reason. | |
| `tool_result_patched` | An extension changed the result of a call. | |
| `message_replaced` | An extension replaced a message before it was saved: the next one in the file with this role and, if it is a result, this `toolCallId`. One with the role `custom` is an entry of the type `custom_message`, which has no role. | `role` |
| `input_rewritten`, `input_handled` | An extension changed what you wrote, or took care of it, so the agent did not see it. | |
| `context_changed`, `request_changed`, `system_prompt_changed` | An extension changed what the model gets, but not the session. The first two come once for each request. | |
| `user_message_sent` | An extension wrote the message of the user that is the entry with this ID. One without this came from you, the application or the parent. | `entryId` |
| `model_changed` | An extension chose the model in the next entry, or the parent did, if `by` is `parent`. | `by` |
| `active_tools_changed` | An extension turned tools on or off. | `tools` with all that are on now |
| `compaction_requested` | An extension, or the parent, asked for the compaction that follows, or for the summary that failed if a `usage` entry follows. | `instructions`, or `isTextOmitted` if they may quote what another handler takes out, `by` |
| `compaction_cancelled`, `summary_replaced` | An extension prevented a compaction, or wrote the summary. | |
| `handler_failed` | A handler or command of an extension failed. For `tool_result` and `message_end`, a `CancelledError` says that it did not finish after an interrupt, so the result or message was saved without its change. | `error` with the type of the exception |
| `dialog` | An extension asked you something. | `dialog` with `confirm`, `select` or `input`, the texts it showed, `outcome`, `answer` |
| `run_aborted` | The run was stopped, by the `extension` if there is one, by the parent if `by` is `parent` in a [child session](#child-sessions), by the failure of `ppi` or an application if there is an `error`, and otherwise by you, the application or a thread of an extension. | `error`, `by` |
| `request_retried` | A request was sent again. It comes right before that. | `request` with `answer` or `summary`, `cause` with `failed` or `overflow`, `attempt` |

The `outcome` of a dialog tells an answer from none:

- `answered`: the `answer` is what you chose or typed, or `true` or `false` for yes or no.
- `dismissed`: you closed it without an answer.
- `ended`: the run, the command or the session ended first. You may not have seen it yet.
- `withdrawn`: the extension stopped waiting. You may not have seen it yet.
- `no_user`: nobody was there to ask, as with `ppi -p`.
- `failed`: the application could not show it, or gave an answer that is none.

A [child session](#child-sessions) has a record of its own, in its own file. What its extensions do is only there, and so is what they ask you, also if the question reaches you through the parent. If an extension of the parent stops the child, or the parent ends, the `run_aborted` of the child has `by` with `parent`, and no tool call, because that call is not in this file: look at the parent's.

**The entries do not hold what an extension took out, with two exceptions.** They only say that a result, a message, your input or the context was changed. The type of an exception is there, but not its text. An extension that is about to remove a secret may quote it in a question, so the texts of dialogs from handlers of `input`, `before_agent_start`, `context`, `before_provider_request`, `tool_result`, `message_start`, `message_update`, `message_end`, `tool_execution_update` and `tool_execution_end` are left out. A tool can return what you answered, so the texts of its dialogs are left out too if any loaded extension handles `tool_result` or `message_end`. Such an entry has `isTextOmitted`, a yes or no, and for `select` the number of the option as `choice`. The exceptions are:

- A handler lets a task ask that was started elsewhere, for example while the extension loaded. `ppi` cannot tell then what the question is about, and records its text.
- A `tool_call` handler quotes the input of a call in its question, and an extension that comes later removes something from that input. What you approved is recorded as you saw it.

**A session can still contain secrets.** Dialogs of commands and all others are recorded with their title, message, options and answer, also what you type, so an extension must not ask for a password with `input`. A tool input that an extension changed is recorded with the secrets that it put in.

The `sha256` tells whether the code was the same. For a file it is that of the file, as `shasum -a 256` prints it. For a function or another object that an application passes, it is that of the file that defines the function or the type of the object. Other modules that they import do not count, also not the helper modules next to a single file, so put an extension with helpers in a directory. For an extension that is a directory with an `__init__.py`, it covers all `.py` files in it and in its subdirectories, as for a package. For a package it covers all `.py` files of the outermost Python package with the extension, but not its other files or its dependencies: it is the hash of the list that `sha256sum` prints for them, sorted by path. For a built-in extension it covers its own file or directory, and the version is that of `ppi`. What links to other directories lead to is covered only if the extension had imported it from there. It is `null` if there is no file to read. For an extension from a file or a directory, it is that of the code that runs, also in a child session after the file was edited. Other files are read right after loading, and those of a package only the first time, because `ppi` runs the same code of it until it ends. An extension that could not be loaded is reported, but is not in the list. Nor does the session tell whether you trust the project: the list has the extensions in its `.ppi`, or not.

**The record explains what happened, but it does not prove it.** Extensions run with the same rights as `ppi`, and can change the file or keep silent about what they do. The same is true for anybody who can write to your files.

If an entry cannot be saved, for example because the disk is full, the run ends with that error like for a message, and no more tools start. If it was your answer to a dialog, the extension gets none.

## Packages

A package bundles extensions, skills and prompt templates for others, or for yourself on another machine. Install one from PyPI, from a git repository, or from a directory:

```sh
ppi install pypi:my-package            # or pypi:my-package==1.2.0
ppi install git:https://github.com/me/my-package@v1
ppi install ./my-package
ppi list
ppi update                             # or ppi update pypi:my-package
ppi remove pypi:my-package
```

**A package runs with all the rights of your user account**: code of it, and of what it needs to be built, can run already while it is installed, then `ppi install` imports its extensions to check them, and they run whenever `ppi` starts. Its skills tell the model what to do. The same is true for all its dependencies. So read it before you install it, and look twice at the name.

- **Restart `ppi` after a change.** A running session goes on with the packages that it started with, also with their skills, and `/reload` does not change that.
- All packages share one environment, together with the libraries of `ppi`, so all their versions are chosen together. If two packages need different versions of a library, or both have a module or file of the same name, the second is not installed, and `ppi` names both. The environment is in `~/.ppi/packages/`, and the virtual environment of your project is not touched.
- `ppi remove` works without network. If the other packages do not load either, it removes the package all the same, and you can go on with the next one.
- A change that fails or is interrupted changes nothing. Each one builds a new environment, and only uses it once all extensions in it can be imported. Old ones are deleted when no `ppi` runs in them any more.
- `ppi install` leaves the versions of the other packages as they are, if that is possible. `ppi update` gets the newest versions of all, or of one. A package with a version or a tag stays at that: install it again with another one to change it.
- If an extension of a package does not load, `ppi` stops, because it may be your permission gate. If an update of `ppi` does not fit a package any more, `ppi` says so, and `ppi update` or `ppi remove` still works.
- `packages` in `~/.ppi/settings.json` is the list, with the packages as you gave them. A relative path starts at `~/.ppi`. When you edit it, or `ppi` itself has changed, the next start prepares the environment again, which can need the network. If you only take out packages, the others stay as they are, also in their versions.
- What a package needs, and what it needs to be built, comes from PyPI, or from the index that you have configured for uv. A `target` or `prefix` for `uv pip` in that configuration is refused, because uv would install there.
- For a private repository, use `git:ssh://git@github.com/me/my-package` with a key in your SSH agent, or a credential helper of git. Nothing asks you for a password, and one in the address is refused, because it would be saved in the settings.

### Write a package

A package is a standard Python distribution. Entry points name what it provides:

```toml
[project]
name = "my-package"
version = "0.1.0"
dependencies = ["humanize"]

[project.entry-points."ppi.extensions"]
word-count = "my_package:extension"

[project.entry-points."ppi.skills"]
my-package = "my_package.skills"

[project.entry-points."ppi.prompts"]
my-package = "my_package.prompts"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

```text
my-package/
├── pyproject.toml
└── src/my_package/
    ├── __init__.py
    ├── skills/
    │   └── greet/SKILL.md
    └── prompts/
        └── review.md
```

**The distribution of `ppi` is called `ppi-agent`, but you import `ppi`.** If your package needs a certain version, write `dependencies = ["ppi-agent>=0.1"]`. The distribution `ppi` on PyPI is another project with files of the same names, so a package that depends on it is not installed.

All packages share one directory for their modules. So give yours a name that no other has, and not one like `extension.py`: two packages with that cannot be installed together.

Each part is optional. An extension names its function, and there can be several. Skills and prompt templates name a directory inside of your Python package, with a dot instead of the slash. It holds [the same files](#instructions-skills-and-prompt-templates) as `~/.ppi/skills/` and `~/.ppi/prompts/`, and needs no `__init__.py`. The names on the left do not matter there. `ppi` finds these files without importing your code. If names are equal, those of the project and of the user win, and then the package that comes first in the list.

`hatchling`, `uv_build` and others put such files into the distribution. `setuptools` does so only if you ask for it: `[tool.setuptools.package-data]` with `my_package = ["skills/**", "prompts/**"]`.

Try your working copy with `ppi install ./my-package`. It stays where it is, and edits to code, skills and prompt templates apply when `ppi` starts next. Install it again after you change its entry points or dependencies. Its extensions load after yours and those of the project, [before the built-in ones](#where-they-are-found).

### Packages in your application

An application that uses the SDK installs packages in its own environment, like any library, and names those that it wants. It never sees those of the `ppi` command:

```python
session = await create_agent_session(packages=["my-package"])
```

`find_packages()` returns the names of all that are installed there, also of those that only another library needs: `packages=find_packages()`. Skills and prompt templates come along, also without `discover`. A name that is not installed raises a `PpiError`.
