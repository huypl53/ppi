# Built-in extensions

`ppi` has eight extensions of its own, `builtin:todo`, `builtin:subagent`, `builtin:background`, `builtin:trace`, `builtin:loop_guard`, `builtin:presets`, `builtin:fallback` and `builtin:check`. They are off until you [turn them on](../first-use.md#turn-on-more). One that is off is not even imported, and adds nothing to a request. A change of the settings applies at the next start or `/reload`.

They load after all others, also with `-e`, so any extension can replace their tools and commands. A name that does not exist is an error that lists the ones that do, and `ppi` does not start. The settings of a project can turn one on once you [trust](project-trust.md) it, and its list replaces yours. An application passes `"builtin:NAME"` in `extensions=`, or `extensions` in `settings=`.

They use only the public API, so yours can do the same. To change one, copy its file and load the copy with `-e`.

## Loop guard

A model that is stuck repeats the same tool call. The guard watches for one that is the same tool with the same input and the same result as the call before it, with no successful `edit` or `write` in between. The third call in a row that repeats one is blocked, and the model gets the reason instead of the result: what it repeated and how often. If the model makes that blocked call again in two more answers, the run is stopped and you are told why. Blocked calls are recorded in the session [like any other](audit.md). A message of the user, or of an extension, such as the end of a [background job](#background-jobs), starts the count again.

"loopGuardLimit" in the settings changes the three. It is a whole number of at least two:

```json
{ "extensions": ["builtin:loop_guard"], "loopGuardLimit": 4 }
```

## todo

The model keeps a list for work with several steps, with its tool `todo`. An item is `pending`, `in_progress`, `blocked`, `done` or `dropped`. The status line shows the progress, and `/todos` the list with the number of each item. The session holds it, so it is the right one after you continue, fork or reload, and after a compaction the model is told what is unfinished. `dropped` is for a step that is no longer needed, and not for one that is hard: that is `blocked`. A dropped item keeps its number and its note, is in no reminder, no result of the tool and no message after a compaction, and is left out of both numbers of the progress. It can come back with another status; `todos` is the way to remove items for good.

An item can have a `note`, one line with what came of it, such as `14 of 14 agree, out/check.txt`. It is shown after the item, as in `2. [x] Check the totals — 14 of 14 agree, out/check.txt`: in `/todos`, for every item; in the result of the tool and in the reminders, for the unfinished items that they show.

Its tool takes one of two things:

- `todos` replaces the whole list. The model reads only the progress line back, because it has just written the items. Each item can have a `note` too. If the model sends the whole list again and leaves out the note of an item whose text is the same, the note stays, or a new list would lose it without a word.
- `update` and `add`, together or alone:
  - `update` changes single items by their number, such as `{"update": [{"id": 3, "status": "done"}, {"id": 4, "text": "Fix the loop", "note": "2 of 2 pass, t.py"}]}`. The number is the place in the whole list. An item of `update` has an `id` and at least one of `status`, `text` (which rewords it) and `note`. An empty `note` takes the note away.
  - `add` appends items, such as `{"add": [{"text": "Run the suite"}, {"text": "Type the hint", "after": 1}]}`. An item has a `text`, and optionally `status` (`pending` if left out), `note` and `after`: the number of an item that exists, or one that comes earlier in the same `add`. Without a list yet, `add` makes one.

  The model reads the unfinished items back, also after an empty `update`, which changes nothing.

**The numbers stay.** An added item gets the next number and comes last in the list; its number never changes until `todos` replaces the list. An item with `after` is only *shown* right behind that item, behind those that were put there earlier. So `/todos` and the tool result can show `1. [x] Read`, `5. [ ] Type it`, `2. [x] Fix the loop`, where 5 was added after 1. A session of an older version goes on with `update` and `add`, and `todos` drops every `after`, because it says the order itself.

A call with a mistake changes nothing, and its error says what to send instead: a number that is not there, an item of `update` without `status`, `text` or `note`, an empty `text`, `todos` together with `update` or `add`, or an `after` that names no item. Another extension can [block a call or change its result](audit.md), and the list is then what the session holds.

The agent is reminded, with a message that you see and that the session keeps under the name `builtin:todo`:

- once for each prompt, after 12 successful calls of `bash`, `edit` or `write` without a list. One that was finished before the prompt does not count.
- twice for each prompt at most, after 12 such calls without an update of a list that is not finished.
- three times for each prompt at most, when it stops and an item is `pending` or `in_progress`. It then goes on, and `ppi -p` prints each answer. That does not happen after an interrupt, an error or an answer that ends in a question mark, and not again once such a reminder has led to no tool call.

What you send while the agent works belongs to the same prompt, and so does what an extension sends. A reminder shows at most 20 items, and the beginning of a long text or note, each with its number in the whole list. A list whose items are all done or dropped counts as finished. After a compaction, the note to the model has the unfinished items, and under `Finished, with what came of it:` the notes of the finished items that have one, at most the last 20. A list with nothing unfinished still gets no note. `"todoReminders": false` in the settings turns the reminders off:

```json
{ "extensions": ["builtin:todo"], "todoReminders": false }
```

## Sub-agents

The model can hand a task to a sub-agent, which works in a [session of its own](child-sessions.md) and returns only its final answer. So a search through many files does not fill the conversation. A sub-agent does not know the conversation: the model has to tell it everything in the task. Several can run at once, up to four, and the rest wait.

There is one agent for all tasks, `general`. Describe others in Markdown files in `~/.ppi/agents/`, or in `.ppi/agents/` of a project that you [trust](project-trust.md):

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
- Without `tools`, `model` or `thinking`, a sub-agent has what the conversation has. `tools` can only take some away: one that is not active in the conversation is missing, and the answer says so. If none is left, the sub-agent does not start. `todo`, `subagent` and `subagent_stop` are never there.
- `imageModel` says how this sub-agent [reads images](#an-agent-that-reads-images).
- An agent of the project wins over yours of the same name, and yours over `general`. The files are read at the start and at `/reload`. `ppi` names each one that it cannot use, and why, and goes on with the others.
- **Your permission gates hold in a sub-agent, too**, and it does not start if one of them would do less there. Their questions reach you, with the number of the sub-agent, which its line shows while it runs, and the start of its task.
- `check`, `loop_guard`, `fallback` and the [image mode of `presets`](#a-model-that-reads-images) work in a sub-agent too, if they are on. What they tell you has the number of the sub-agent. If the loop guard stops one, the model of the conversation gets the reason. If a sub-agent goes on with a fallback model, its answer is that of the new model, and the model of the conversation stays. The other built-in extensions are never there.
- Ctrl-C stops all sub-agents with the commands that they run, also those in the background. What they have changed until then stays.

You see what each one does while it runs. `/agents` lists all of the session with the start of their tasks, what they used with all follow-ups, and their files, which hold everything that they did. They lie in a directory next to the file of the session, with its name. What they cost is part of the total, and `ppi` warns you if it does not know the price of a model. If one fails, or is stopped, the model is told the cause.

**A follow-up** goes to a sub-agent that has ended, as the next message of its own conversation. So the model can ask "why 09 and not 03?" without paying for all the reading again. It passes the number of the sub-agent as `follow_up_to` of `subagent`. The sub-agent still knows all that it did, and has the same model, tools and instructions. Without `follow_up_to`, a new one starts that knows nothing, and so does not defend an earlier answer.

- A sub-agent can have 3 follow-ups. Its answer ends with how many are left, such as `[sub-agent #3, 2 follow-ups left]`. Set another number with `"subagentFollowUps": 5` in the settings, or for one agent with `followUps: 5` in its Markdown file, which wins. With 0 there are none. One that fails before the model has answered does not count.
- **What you restrict counts for it too.** `ppi` compares before each follow-up. If a tool of the sub-agent is not active in the conversation any more, or a permission gate has [changed what it hands on](child-sessions.md#keep-one-for-further-prompts), such as after `/readonly`, the follow-up is refused, and the model can start a new one. `/preset` ends none.
- A sub-agent stays open for that after its work, and then does not count for the limit of four. At most 8 do. Then the one that was unused for longest is closed. One that failed or was stopped in its first task is closed at once, and so is one that you interrupt in a follow-up.
- Follow-ups to the same sub-agent run one after the other, and those to others at the same time.
- After `/reload`, `/new` or in a continued session, none of the earlier ones can be continued. The model then gets an error that says so.

**In the background**, the conversation goes on while a sub-agent works. The model chooses that with the input `background` of `subagent`, and gets the number of the sub-agent at once. When it ends, the model gets a message with its number and its answer, or the cause of its failure: at the next chance if it works, and otherwise at once, and goes on with that. It can stop one with `subagent_stop`. The status line shows how many run.

- With `background: true` in its Markdown file, an agent always runs there. `"backgroundAgents": false` in the settings takes the choice from the model, and then this line of the file counts for nothing.
- The limit of four counts all sub-agents together.
- A follow-up can run there too. One that works there gets none until the model has its answer.
- The questions of your permission gates reach you while the conversation waits for you, too.
- When nothing else runs, Ctrl-C stops the sub-agents in the background, and does not leave `ppi`. The model reads that with your next message.
- **They end with the session**, also at `/reload`. `ppi` says which ones it stopped, with `-p` on stderr, and the model reads it if you continue the session. `ppi -p` does not wait for them, so set `"backgroundAgents": false` where a script needs their answers.

### An agent that reads images

A model that reads only text can ask one that sees. Turn on `builtin:presets` too, and describe the reader, such as `~/.ppi/agents/eyes.md`:

```markdown
---
name: eyes
description: Looks at an image file and answers questions about it.
model: local/eyes
imageModel: main
tools: read
---
Answer only from what you see. Copy text and numbers exactly.
```

The conversation gets only its answers, and can ask it again with `follow_up_to`: it still has the image. `imageModel` counts for this agent only, whatever preset the conversation uses:

| `imageModel` | The sub-agent | It needs |
| --- | --- | --- |
| `main` | gets the image from `read` | a model that reads images, and `read` |
| not set | reads images as the conversation does | |

If something is missing, `ppi` says what, with the name of the file: at the start if the file alone shows it, and otherwise when the sub-agent starts.

## Background jobs

With `background`, the model can start a command that runs on while the conversation does: a build, a long test, a server. Its tool `bash` gets one more input for it, `background`. So your permission gates for `bash` see such a command like any other, and so does the [audit](audit.md). Without that input, `bash` does what it always does.

When a job ends, the model gets a message with its number, its exit code and its output, at the next chance if it works, and otherwise at once. It then goes on with that. Until then it can look at the output so far with `job_output`, and stop the job with `job_stop`. You see how many jobs run in the status line, and `/jobs` lists them all with the last line that each has written.

- At most four jobs run at once. `"backgroundJobs": 2` in the settings changes that. One too many is refused, and the model is told why.
- A job runs as long as anything that its command has started, so also a server that the command leaves behind with `&`. Stopping it ends all of that at once. Only what puts itself into a process group of its own gets away, as it does from `bash`.
- Ctrl-C stops the agent and its [sub-agents](#sub-agents), and no job. To end one, ask the model to.
- **All jobs end with the session**, also at `/reload`. `ppi` says which ones it stopped, with `-p` on stderr, and the model reads it if you continue the session. `ppi -p` does not wait for them, because a server would never end.
- The model gets the end of long output, at most as much as from `bash`, and the path of a file with all of it. It is in the temporary directory, only you can read it, and nobody deletes it.
- If another extension has a `bash` of its own, there are no jobs, because they would go around it. [Child sessions](child-sessions.md), and so sub-agents, have none either.

## trace

`/trace` opens the session in your browser, and shows the address. The page has every message, thinking, tool call with its output, failed request, change of the settings and [audit entry](audit.md), also of branches that you have left. With [`auditChanges`](audit.md#what-an-extension-changed) in the settings, it also has what an extension changed. You can search in it, and show only the errors. What is saved while the page is open appears within about two seconds, and you keep your place: only at the end of the page does the view go along. _Auto refresh_ turns that off, and _Reload_ then shows what has come since.

| Command | Shows |
| --- | --- |
| `/trace` | this session |
| `/trace 0199c3f2` | the session whose ID starts with that, of any directory |
| `/trace path/to/session.jsonl` | the session in this file, such as that of a sub-agent, which `/agents` names |
| `ppi -p /trace` | a list of all sessions, latest first |
| `ppi -p "/trace 0199c3f2"` | the same page without a conversation, until you press Ctrl-C |

- After `/trace `, a menu offers the 20 latest sessions of all directories, with their time and first message. Type the start of an ID to find an older one, unless you have renamed its file.
- The page only reads the file. It loads nothing from the internet.
- **Who has the address can read the session**, with all that the agent has read. Only programs on your computer can reach it, and it has a random part that they would have to know.
- A message appears once it is complete, because the file has it only then. A page that you cannot see asks for nothing until you come back to it.
- It ends with `ppi`, and at `/reload`, `/new` and `/resume`. A page that is still open says so, and keeps what it shows. `/trace` gives you a new address.
- Without a prompt there is nothing to show yet, and with `--no-session` there never is.

## Fallback

When the present model keeps failing, the work goes on with the next one in a list that you give. The list is in order, and each name is `provider/model`, or the ID alone of a model that is known:

```json
{
  "extensions": ["builtin:fallback"],
  "fallbackModels": ["proxy/glm-5.3-flash", "proxy/claude-fable-5", "proxy/gpt-6-luna"]
}
```

- `ppi` sends a request that failed only for now again, as [always](running.md#when-a-request-fails). If the last attempt fails too, the model is switched to the one after the present one in the list, you are told, and the agent goes on with the same work. The new model gets its own retries, and so on down the list.
- After the last model of the list, or with a model that is not in it, the run ends with the error, as without the extension.
- A model of the list whose API key is missing cannot be asked. When the switch comes to it, you are told which model is left out and why, with the variable to set, and the one after it is tried. If no model of the rest can be used, the run ends with the error of the one that failed, as after the last of the list. Nothing is said of a model without a key while no model fails.
- A model that was switched to stays until you choose another one. Going back by itself is not done, and neither is choosing by price or quota.
- A wrong key, a refused request and an interrupt do not switch: that is a mistake to fix, and not an outage.

How often `ppi` tries again is `retry.maxRetries` in the settings. A name in the list that is not known is an error at the start that names it, and **no request goes out** until you repair the settings and `/reload`. The user message that makes the next model go on is in the session.

## check

A command runs on a file right after `edit` or `write` changed it, so the model learns of a syntax error, a wrong name or import, or what the linter says from the result of the change that made it, and not some calls later. `"checkCommands"` in the settings maps a pattern for the path to a shell command:

```json
{ "extensions": ["builtin:check"], "checkCommands": { "*.py": "ruff check --quiet \"$FILE\"" } }
```

- After an `edit` or `write` that succeeded, each command whose pattern fits runs in the working directory, with the absolute path of the file in the environment variable `FILE`. The path is never put into the text of the command, where a file name could run something.
- A pattern without `/` is compared with the name of the file, one with `/` with its path from the working directory. As in a shell, `*` and `?` do not match a `/`, and `**` does. So `*.py` fits every Python file, `src/*.py` those directly in `src`, and `src/**/*.py` all below it.
- A command that ends with a status other than 0 adds to the result of the change which command ran, the status and what it said, shortened as the output of `bash` is. The change stays, and the result is no error, because the file was changed. A command that ends with 0 adds nothing, whatever it printed.
- A command has 10 seconds, or `"checkTimeout"`, a number of seconds above 0. One that takes longer is stopped with all it started, and the result says so. Ctrl-C stops it as well.
- A command that cannot be run, because it is not installed, is told to you once for a session, and not to the model: it cannot repair that.
- Several changes in one reply run one after the other, each with its check, so each result tells of the file as that change left it.
- The settings of a project count only once you [trust](project-trust.md) it, as with all its settings. A `checkCommands` that is not an object, a pattern that cannot be used, an empty command, or a `checkTimeout` of 0 or less is an error that names the key and what it takes, and `ppi` does not start.

Its limits: a file that `bash` changes is not checked, and nothing is checked at the end of the answer. A command should not change the file: the model is not told, and its next `edit` may not find the text.

## presets

A preset is a model and a thinking level that you switch to together, for example a cheap one for small changes and a strong one for hard ones. You name them in the settings, under `presets`: each is an object with `model`, as `provider/model`, and `thinking`, a thinking level. So `"presets": {"cheap": {"model": "local/flash", "thinking": "low"}}` makes one named `cheap`. A key other than `model`, `thinking` and `imageModel`, a thinking level that does not exist, or an `imageModel` other than `"main"`, is an error that names the preset.

- `/preset strong` switches to a preset from the next request on. The session records the model and the level as it does for `/model`, and names `builtin:presets` in the [audit](audit.md). `/preset` lists them and marks the one in use with a `*`, and after `/preset ` a menu offers those that have what you type in their name.
- `ppi --preset cheap` starts with one. The first request already has its model and level.
- A name that is not in the settings is an error that lists the ones that are, and nothing changes.
- A preset whose model is unknown is named in an error at the start, and **no request goes out** until you fix it, also when you did not choose that preset: repair the settings and `/reload`. A provider that takes any model name, such as an OpenAI-compatible endpoint, knows every model as far as `ppi` can tell, so the server's error tells you then.

Nothing chooses a preset by itself. A new session starts with the default model, and a continued one with the model and level it had, unless you give `--preset`. That counts only at the start: in a conversation, `/new` keeps the present model and level, and `/resume` takes those of the session. A preset sets the model, the level and, as below, the model that reads images: instructions are not part of it.

### A model that reads images

A model that reads images is not always the one that drives an agent best, so the main model may read text only. A preset has a third key, `imageModel`, and [which models read images is declared](running.md#models), not found out:

```json
{
  "extensions": ["builtin:presets"],
  "presets": {
    "native": {"model": "local/eyes", "thinking": "high", "imageModel": "main"},
    "cheap": {"model": "local/flash", "thinking": "low"}
  }
}
```

| `imageModel` | Behaviour |
| --- | --- |
| `"main"` | The model reads images itself: `read` gives it the image. |
| not set | `read` reads text. |

To have another model read images, [describe an agent](#an-agent-that-reads-images). Until 0.3.0, `imageModel` could also be `provider/model`, for a tool `look`. That is now an error that says how to change it. Sessions with calls of `look` still work.

- **Native.** With `"main"`, `read` gives the model an image file as it is, with a line that names the file and its type, as pi does. A text file is read as text, whatever its name says. The model is told once in the conversation that `read` now gives it images, and again after a compaction. If another extension has a `read` of its own, it is left alone.
- A preset whose `model` with `"main"` does not read images is an error at the start that names the preset and says what to add to its entry in `providers.<name>.models`. As with an unknown model, no request goes out until it is repaired.
- The mode is that of the preset chosen last, also one without `imageModel`, which ends it. `/model` does not change it. The session records each choice, so `--continue`, `/resume` and `/reload` have the same mode again. A conversation that chose none is as without it, also after `/new`, which keeps the model and the level but no mode.
- **A [sub-agent](#sub-agents) reads images as the conversation does when it starts**, also after `/preset` and `/reload`, unless its file has `imageModel`, which wins for that sub-agent alone. It keeps the model and the thinking level of its Markdown file, or of the conversation: `--preset` does not change them. With `"main"`, `read` gives it images only if its own model reads them, and is otherwise as without a preset. That also holds for the model that `fallback` switches it to. `/preset` in the conversation changes nothing in a sub-agent that runs.
- `ppi` does not make an image smaller, because that needs another dependency. An image over 3.4 MB, or a PNG with a side of more than 8,000 pixels, is an error that states the limit; make it smaller and try again. If a provider refuses an image with `"main"`, it refuses each later request too, because the conversation holds the image: go on with a preset without `"main"`, or with `/new`.
- A missing file or one that is too large gives an error result from `read`, not an empty answer.
