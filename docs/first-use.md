# First use

First [install `ppi`](../README.md#start). Then `ppi -p "..."` answers one prompt and exits, and `ppi` alone opens a conversation.

## In a conversation

- `/help` lists the commands and keys, also those of extensions, skills and prompt templates. `/quit` leaves.
- A word that looks like a command and is none is not sent, and stays in the editor to be corrected: `/trace` without `builtin:trace` says how to turn it on, `/modle` names `/model`, and anything else points to `/help`. A path such as `/tmp/x.py is broken` is a message as before. To send a text that looks like a command anyway, start it with a space.
- While the agent works, Enter sends a message that steers it, and Alt-Enter one that waits until it is done.
- Up in the first line of the editor takes back all of your messages that the agent has not been sent yet, and it goes on working. They come before what you had typed. Enter or Alt-Enter queues the text again as one message, and if you clear it, nothing is sent.
- Ctrl-C stops the agent and gives you back those of your messages that it has not been sent yet.
- Ctrl-S puts the message you are writing aside, with the cursor where it is, and empties the editor, so that you can ask something short first. In an empty editor, Ctrl-S brings back the one that was put aside last, so pressing it twice gives you your draft as it was. There can be any number of them, also while the agent works, and they stay until `ppi` ends, also over `/new` and `/resume`. `/stash` lists them, the newest first, and brings back the one you choose. The line at the bottom counts them. Nothing of this is sent or saved.
- When nothing runs, Ctrl-C clears the message, and Up brings it back, as one that Ctrl-S gave back: it is not sent until you press Enter.
- `/model provider/model` uses another model from the next request on. After `/model `, a menu offers the known models that have every part you type in their name: `/model son anth` finds Claude Sonnet, and Tab takes the first. `/model` alone lists them and asks for one. Both show the context window and the prices per million tokens, if known, and which models lack an API key.
- `@` at the start of a word searches the files and directories below the current one. `@ppi/inter` finds those with both parts anywhere in their path. Enter or Tab puts the marked one into the message, without the `@` and in quotes if it has spaces. In a directory that you chose, the search goes on with what you type next. The search leaves out what git ignores, or hidden directories where there is no git. If you mean the `@` itself, close the menu with Escape, or type a space after the word.
- Tab completes the path at the cursor, also one that begins with `../`, `~/` or `/`. If there are several, a menu offers them.
- `/thinking high` sets how much the model thinks from the next request on. After `/thinking `, a menu offers the levels that the present model takes and what each means, and `/thinking` alone lists them and asks for one. A model that cannot be asked to think says so, and only has `off`. If the model does not have the level, it gets the next higher one, and `ppi` says which. A name that is no level is an error that lists them, and changes nothing.
- The line at the bottom shows the model, its thinking level unless that is `off`, how full its context window is, and the tokens and cost of the whole session. The share turns yellow at 70 % and red at 90 %. If the size of the window is not known, you see the number of tokens in it instead. While the agent works, the line also counts the seconds, but not those in which a question waits for you. A narrow window leaves out the tokens and the cost first.
- If you change the size of the window during an answer, older copies of the unfinished text can stay above, where you scroll back. The screen itself is right, and so is the session.
- `/compact` summarizes the older part of the conversation, with what you write after it as instructions. A long one is [compacted by itself](reference/running.md#long-conversations).
- `/new` goes on in a new session, with the present model and thinking level. `/resume` lists the other sessions of this directory, and goes on in the one you choose. Both first [end the present one](reference/running.md#sessions).
- `/name Fix the parser` names the session, and `/session` shows its file, ID, name, messages, tokens and cost.
- Of tool output you see the last five lines. The session holds all that the model got.

## Choose a model

The default is Claude Opus 5.6. For another one, use `--model provider/model`, or write it into `~/.ppi/settings.json`. There you can also add any service that speaks OpenAI's chat completions API, such as Ollama on your own computer:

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

The providers `anthropic` and `openai` are built in, and read their keys from `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`. `--thinking high` lets a model think more, and `--usage` shows the tokens and cost after the answer, or when you leave a conversation. [More about models](reference/running.md#models).

## Go on later

Every conversation is saved as a session:

```sh
ppi -n "Fix the parser" -p "Which tests fail?"
ppi -c -p "Fix the first one"
```

`-c` continues the latest session of the current directory, and `-n` gives one a name. `-r` lets you choose one, as `/resume` does in a conversation. The files are in `~/.ppi/sessions/`, in a subdirectory for each project, and `ls -t ~/.ppi/sessions/*/*.jsonl | head -1` names the newest. [More about sessions](reference/running.md#sessions).

**A session can contain secrets**: it holds everything you and the model wrote, what the tools returned, and what you answered to extensions. The commands of the model see your environment, so one like `env` puts your API keys into the session. Only your user account can read the files. Use `--no-session` to save nothing.

## Tell it about your project

Write what the model should always know, such as how to run the tests, into an `AGENTS.md` in your project.

For a prompt that you need again and again, write a prompt template. As `~/.ppi/prompts/review.md`, this one becomes the command `/review`:

```markdown
---
description: Review a file
argument-hint: "<file> [focus]"
---
Review $1. Focus on ${2:-correctness}.
```

```sh
ppi -p "/review main.py 'error handling'"
```

A skill holds directions that the model reads only when a task calls for them. [More about all three](reference/guidance.md).

A project can bring skills, prompt templates, settings and extensions of its own. `ppi` asks before it reads them, because they can come from anybody who wrote to the repository. [What a yes covers](reference/project-trust.md).

## Turn on more

Eight extensions come with `ppi`, and are off. With `todo` the model keeps a list for longer work, with `subagent` it hands tasks to other agents, with `background` it runs commands while you talk on, `trace` shows a session in your browser, `loop_guard` stops a model that repeats the same tool call, `presets` switches the model and thinking level together, `fallback` goes on with another model when one keeps failing, and `check` runs a linter on a file right after it was changed. Turn them on in `~/.ppi/settings.json`, or for one run with `-e builtin:todo`:

```json
{ "extensions": ["builtin:todo", "builtin:subagent", "builtin:background", "builtin:trace", "builtin:loop_guard"] }
```

[What they do](reference/built-in-extensions.md).

## In a script

```sh
git diff | ppi -p "Review this change."
```

What you pipe to `ppi` comes before the prompt. [What to know about it](reference/running.md#piped-input).

With `-p`, stdout holds only the answer. Warnings and errors go to stderr, and the exit status is 1 if there is no complete answer. `--tools` allows only the tools that it names. For a program that wants to follow what happens, there is a [JSON mode](reference/running.md#json-mode).
