# Instructions, skills and prompt templates

| What | Yours | Of a project, once you [trust](project-trust.md) it |
|---|---|---|
| Instructions | `~/.ppi/AGENTS.md` | `AGENTS.md` in the current directory and all above it, **also without trust** |
| Skills | `~/.ppi/skills/`, `~/.agents/skills/` | `.ppi/skills/`, and `.agents/skills/` from the current directory up to the root of the repository |
| Prompt templates | `~/.ppi/prompts/` | `.ppi/prompts/` |

- **Instructions** are part of every request. One file of each directory counts: the first of `AGENTS.override.md`, `AGENTS.md` and `CLAUDE.md`. Yours come first, and those of the current directory last.
- **A skill** is a directory with a `SKILL.md`, which begins with its `name` and a `description` of when to use it. The model is told only these two and the path, and reads the file when a task calls for it. `/skill:name` sends the whole text at once, followed by what you write after it. With `disable-model-invocation: true` that is the only way to use it.
- **A prompt template** is a Markdown file that becomes a command, as in the [example](../first-use.md#tell-it-about-your-project). It sends the text with your arguments in it. An argument with spaces goes in quotes.

`$1` is the first argument, `$@` or `$ARGUMENTS` all of them, `${@:2}` those from the second on, and `${1:-text}` has a default.

Both kinds of commands also work with `ppi -p "/review main.py"`, and in messages that you send during an answer. If names are equal, the project wins over you, and `.ppi` over `.agents`. The commands of `ppi` win over those of extensions, and these over prompt templates.

The files are read when `ppi` starts. `/reload` reads them again, and the model gets what has changed with your next message. A file that cannot be used, or is larger than 1 MB, is left out, and `ppi` says why. The lines between the `---` are YAML of at most 64 KB. `ppi` reads `name`, `description`, `disable-model-invocation` and `argument-hint`, and skips all other fields. A text that contains a colon and a space needs quotes.

## If you come from pi

What you have written for pi works without changes. Copy your own files from `~/.pi/agent/` to `~/.ppi/`, and those of a project from `.pi/` to `.ppi/`. `AGENTS.md`, `CLAUDE.md` and `.agents/skills/` stay where they are.

What is not as in pi:

- `.gitignore`, `.ignore` and `.fdignore` in a directory of skills are not read.
- On macOS, a file named `skill.md` counts as a `SKILL.md`.
- After `/skill:name`, a line break or a tab can also come before your text, and not only a space.
- `ppi` does not warn about a name that breaks the rules for skills, unless it has white space and so no command, or about a very long description.
- A mistake in a field that `ppi` does not read does no harm.
