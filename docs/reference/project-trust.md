# Project Trust

The extensions, settings, skills, prompt templates and [agents](built-in-extensions.md#sub-agents) in the `.ppi` and `.agents` directories of a project can come from anybody who wrote to the repository. Extensions run with all the rights of your user account, `.ppi/settings.json` can send your messages and API keys to another address, and a skill can tell the model to run a program. So `ppi` reads none of these files before you approve the project. It only looks for their names, and asks when a conversation starts:

- Your answer is remembered in `~/.ppi/trust.json`, by the path of the directory without symbolic links. Another spelling of the path, as macOS allows, is the same directory. To change the answer, edit or remove the entry there. `/reload` reads it again: a no then counts at once, and without an entry the yes that you gave since the start still does. Without an answer, `ppi` starts without these files and asks again next time.
- With `ppi -p` and `--mode json` nobody is asked. A project without a decision is not trusted, and stderr names what was skipped.
- `--approve` loads the files for one run, and is not remembered.
- If `trust.json` is damaged or cannot be read, nothing is trusted.

Know what a yes covers:

- It also counts for the directories inside of the project, unless they have a decision of their own, and so for a repository that is cloned into it.
- It also counts for later changes, so look at `.ppi` and `.agents` after a `git pull`, and for whatever else is put at the same path.
- An extension can import and run any other file, and a skill can name other files for the model.

**Instructions need no yes**: the model gets the `AGENTS.md` of any project that you start `ppi` in, so look at it first. Unlike in pi, there is one exception: if it is a link that leads out of the repository, or into its `.git`, `ppi` asks, because it could be any file of yours. This holds for each directory above, too, with the repository that it belongs to. If it belongs to none, or to one that holds your home directory, the link must not lead out of the directory itself. Links in `~/.ppi` and directly in your home directory are your own. **`ppi` does not notice a link to another file in the repository, such as an `.env` that Git ignores.** Its content is sent, so look at links in a repository that you do not trust.

Trust is no sandbox, and a no is no protection from the rest of the project: the model can still read its files and be misled by them, and run its programs. `ppi` does not import modules from the current directory, unless you tell Python to, for example with an empty entry in `PYTHONPATH`. What you name with `-e` runs without a question, wherever it is.

The settings of a project are merged with yours, and win. Lists are replaced as a whole. Its `packages` are ignored. In your home directory, `.ppi` is your own, and needs no approval.
