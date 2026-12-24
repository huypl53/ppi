# Project Trust is bound to the directory, and libraries win over a project's modules

A project can bring extensions and settings in its own `.ppi` directory. Both can take over the user's account or keys, so a cloned repository must not get them loaded by being opened. Until the user approves the project, ppi only lists these files, and reads or imports none. If they cannot even be listed, that stops ppi only in an approved project, or a repository could keep ppi from starting.

As in pi, the decision belongs to the path of the directory, without symbolic links, and also counts for the directories inside of it, where a closer decision wins. Directories are compared by identity, because macOS finds one under several spellings, and a no must hold for all of them. A yes does not follow a symbolic link that has since taken the place of the directory. `~/.ppi/trust.json` holds the decisions, which only the user can write. A store that is damaged or cannot be read never means yes, and ppi does not overwrite it. A reload asks for the decision again, so a saved no takes effect in a session that runs. Print and JSON mode never ask, and `--approve` holds for one run.

The modules next to an extension become submodules of a module that belongs to this one load of it. So two extensions can each have a `helper`, a reload gets edited helpers, and nothing is added to `sys.path`. A plain `import json` in an extension gets the library, also with a `json.py` next to it, which only `from . import json` reaches. Python does the opposite for scripts, but an extension given with `-e` can lie in a directory that nobody has approved.

After a failed reload, the command keeps the conversation but sends nothing to the model until a reload succeeds, because the extension that is missing may be the permission gate. This follows from the rule that ppi does not start with an extension that does not load.

## Considered Options

- **Binding the decision to the contents**, by a hash of the files: safer against a later `git pull`, but rejected because every edit would ask again, users would learn to say yes, and the files that an extension imports are not known before it runs. The question says that later changes are included.
- **`sys.path` for helper modules**: rejected because a project could then replace any library that is imported later, for all of ppi, and two helpers with one name would collide.
- **Keeping the old extensions when a new one does not load**: rejected because they have been told to end by then, and pi loads after that too. Settings are read before, so a mistake there changes nothing.

## Consequences

Trust is no sandbox, and does not cover what the model reads or runs in the project. Later kinds of project resources must be listed for the same question before they are read.

Skills and prompt templates are such resources, also the skills in `.agents/skills` of the directories above, up to the root of the repository. A yes for a directory therefore covers skills that lie outside of it. Each resource has a kind, and what can do the most is listed first, because the question names only ten.

Agent files are listed for the question also while the extension for sub-agents is off. A yes stays, and will count for them once it is on, or once another extension reads them. Listing them only then would hide that, and the core would have to know who reads them. So a project that has nothing but agent files is asked about, too.

Instructions are read without a yes, as in pi and as the spec says: the model can read `AGENTS.md` anyway, and asking about every repository would teach users to say yes. The exception is ours. If the file is a link to a place outside of the repository, it is a resource that needs a yes. Otherwise opening a cloned repository would send any file it names, such as a private key, to the provider.

This is decided for each file at the moment it would be read, and by the repository of its own directory, because the directories above can belong to another one, or to none. Then the directory itself is the limit. A repository that holds the home directory does not count, and `.git` is never inside, because its configuration can hold a token. A link to an untracked file in the repository is not noticed: only Git could tell, and asking it for each start is not worth that.
