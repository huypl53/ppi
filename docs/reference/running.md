# How ppi runs

What the guide on [first use](../first-use.md) leaves out.

## Models

The settings in `~/.ppi/settings.json`, as in the [example](../first-use.md#choose-a-model):

- `openai` uses OpenAI's Responses API, and every other provider chat completions. `"api": "openai-responses"` or `"api": "openai-completions"` in a provider chooses the other one. OpenAI is asked to store nothing.
- `ANTHROPIC_BASE_URL` in the environment sends the requests and the key for `anthropic` to another address, such as a proxy. It wins over the settings, but not over an address that an extension gives.
- `apiKey` names the environment variable that holds the key. Keys are never stored in the file. Leave it out if the endpoint needs none.
- An entry in `models` adds a model, or changes the given fields of a built-in one. `cost` is in USD per million tokens. If the prices of a model are not known, `ppi` warns and records a cost of zero. The warning also says so if the `contextWindow` is not known, which [compaction](#long-conversations) needs.
- `"reasoning": false` in an entry says that the model cannot be asked to think. It only has the thinking level `off`, whatever `--thinking` or a preset asks for, and no request asks it for a level. Every model of the built-in list can think, and so can one that says nothing, as [below](#thinking-level).
- `"input": ["text", "image"]` in an entry says that the model reads images, and `["text"]` that it does not. Every model of the built-in list reads them, and any other only if its entry says so. A model that does not gets a short note in place of each image. The session keeps the image, so another model that you choose later gets it.

A name that is nearly that of a setting is a warning at the start and after `/reload`, also in the file of a trusted project: `"fallbackModel" is not a setting. Did you mean "fallbackModels"?` Any other name that `ppi` does not know is ignored without a word, because extensions have settings of their own.

`--thinking` takes `off`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. The session records the level, and goes on with it when you continue it. If a model of the built-in list does not have the level, `ppi` says so and uses the next higher one. The default is `medium`, but a model that is not in the list is asked to think only if you choose a level, because many servers refuse to be asked.

### Thinking level

The levels a model takes are those it really gets. As in the catalog of pi 1.11.0, every built-in model takes `low`, `medium`, `high`, `xhigh` and `max`, and Claude Haiku 5.5, GPT-6.1 Terra and GPT-6 Luna also `off`. None takes `minimal`. A model that is in no built-in list takes them all once you choose one, and one with `"reasoning": false` only `off`.

In a conversation, `/thinking LEVEL` sets the level for the rest of the session, and `/thinking` alone shows the present one and lets you choose. After `/thinking `, the menu offers the levels that the present model takes. The session records a change, and not the same level again. A request that runs keeps its level, so the new one is asked for from the next request on.

## Commands and files

A process that a command leaves in the background, such as a server, keeps running when the command ends, and also when `ppi` does: stop it yourself, or ask the model to. A command that times out or is interrupted is killed with everything it started. Output that is too long for the model is saved in full to a `ppi-bash-*.log` file in the temporary directory, which only you can read.

## Piped input

With `-p` and `--mode json`, what is piped to `ppi` comes right before the prompt, without anything in between. Without a prompt, it is the prompt. It can be 10 MB at most.

- `ppi` waits for its end, and says so on stderr after two seconds. In a shell loop, or if the program that starts `ppi` leaves stdin open, add `< /dev/null`.
- A command such as `/review` runs only from the prompt, or if there is nothing but the piped text. So do not pipe a text that you do not trust without a prompt.
- `-r` and `--fork` read your choice from stdin instead.

## Sessions

A session is a file in the format of the coding agent pi, so pi can open a copy of it. It also tells what extensions changed: see [Audit](audit.md).

- `--session` continues a session by its path or the start of its ID.
- `--fork` takes a path or an ID, lets you choose one of your messages, and goes on from before it in a new session. You can also choose the whole session. The old one stays as it is.
- `--import` copies a session of pi, and continues the copy. `ppi` never writes to pi's own files.

In a conversation, `/new` and `/resume` leave the session as if you left `ppi`: background jobs and sub-agents end, and extensions clean up. The next session loads the settings and extensions as they are now, and the other options that you started `ppi` with stay. While the agent or a command works, both are refused. If the next session cannot be used, `ppi` says why and you stay in the present one. If an extension hangs in the end of the old session, Ctrl-C cuts that short. If it hangs in the start of the next one, Ctrl-C leaves `ppi`.

A session works in the directory it was started in, also when you continue it from another one. A fork moves to the current directory. Only one process can have a session open.

If `ppi` is killed or the computer stops, the answer that was being written is lost. `-c` goes on without it, as pi does, and does not say so. The model is told that a tool call without a result has none, although the tool may have done its work.

## When a request fails

If the provider is overloaded, limits the rate or drops the connection, the request is sent again after 2, 4 and 8 seconds. What went wrong is shown on stderr. Text of an answer that broke off stays on stdout, and stderr says that it is incomplete. The session keeps every attempt, but the model does not see the failed ones. An answer that ends normally, but has neither text nor a tool call, counts as such a failure too. The same request would often fail the same way, so the model also gets a message that says so and asks for smaller steps. It stays in the session. A wrong key, a refused request and an empty account are not tried again. A `retry-after` header is not read.

A tool call can be cut off the same way: some servers of the chat completions API take a text in the arguments, such as `data: [DONE]`, for the end of their own stream, and end the answer as if nothing were wrong. The arguments then end before their JSON does. Nothing is run, and the model is told that the call arrived incomplete, with the last characters that arrived and the advice to send a smaller call, or to write that text in pieces. Arguments that are complete but wrong keep their message.

`retry` in `~/.ppi/settings.json`, or in the settings of a project, decides how often that happens and how long is waited, as in pi and as in `{"retry": { "maxRetries": 5, "baseDelayMs": 2000 }}`:

- `maxRetries` is how often a request is sent again at most. The default is 3.
- `baseDelayMs` is the wait before the first retry. Each later wait is twice as long. The default is 2000.
- `maxAgentDelayMs` cuts every wait short at this many milliseconds. The default is 60000.
- `"enabled": false` turns all of it off, so the first failure ends the run.

A number must be zero or more, and is checked when `ppi` starts, also after `/reload`. A gateway whose rate limit lasts longer than the 14 seconds of the defaults needs `maxRetries` and `baseDelayMs` of its own, such as five retries from 4 seconds. The request for a summary of a compaction is sent again the same way. An application that embeds the agent passes the same settings to `create_agent_session(settings=...)`.

## When a provider sends nothing

A connection can die without either side being told: a laptop is suspended and resumed, or a NAT or a proxy forgets the connection. `ppi` then waits only as long as a provider may send nothing, and sends the request again as after any transient failure, as above. `httpIdleTimeoutMs` in `~/.ppi/settings.json`, or in the settings of a project, is that longest time without any byte, before the headers or between two parts of the body, as in pi and as in `{"httpIdleTimeoutMs": 900000}`:

- The default is 300000, as in pi: five minutes without any byte ends the request. Ten seconds to connect stay, whatever the value.
- It is not a limit on the whole answer. An answer that takes an hour, but never pauses for five minutes, is complete. A provider that sends pings while the model thinks is not cut either, because any byte counts.
- `0` and `"disabled"` turn it off, so a silent provider is waited for forever. A number as text is read, such as `"900000"`, and one with a fraction rounds down.
- Any other value is refused when `ppi` starts, also after `/reload`, and nothing is sent to the provider.

After the last retry, the error says that the provider sent nothing for that many seconds. Some models think for minutes without sending anything, above all with a high thinking level: if a good answer is cut, raise the setting. An application that embeds the agent passes the same settings to `create_agent_session(settings={"httpIdleTimeoutMs": 900000})`.

## Long conversations

A long conversation is compacted: the model writes a summary of the older part, and gets that instead from then on, followed by about the last 20,000 tokens word for word. This happens when less than 16,384 tokens of the context are left, or half of it for a small model, if its `contextWindow` is known. If the provider refuses a request because the conversation is too long, or cuts an answer off before the model's own output limit, `ppi` compacts it and sends the request again, once. The session file keeps everything, and `--usage` counts the summary. The request for the summary also has what a `context` handler of an extension hides from the model. If it cannot be written, the conversation goes on as it was.

What is kept is measured as the provider counts. `ppi` estimates four characters per token, which is about right for English, but many other languages need a token for every two. So it compares the counts of the answers so far with its own estimate, and corrects that by up to four times. Until there are two answers of the same model, or if they report no usage, the estimate counts as it is. What a `context` handler of an extension takes out of the requests is left out of both sides, so the rate is that of what the provider really got. The kept part is still measured as the session has it, with what a handler will take out of it later, so after a compaction less than `keepRecentTokens` is sent, which is safe.

When the cut falls inside a turn, `ppi` also keeps the user's request word for word, with its images, right after the summary. A summary may not copy a JSON key or a column name exactly, and the model needs it for the rest of the turn. This is not in pi. The compaction entry names the message in its field `requestEntryId`.

- The request is the last message of the user before the cut. A `custom` message of an extension is not, and neither is one that it sent with `send_user_message`, unless you typed the command that sent it. Only if the user sent nothing before the cut, the last one of an extension counts.
- A request larger than half of `keepRecentTokens` is left to the summary, and nothing takes its place.
- After a request that was refused as too long, the user's request and the recent part together are at most half of the conversation, so less of the recent part is kept beside it. If the request alone is more than that, it is left to the summary.
- A request that was left out for lack of room comes back with the next compaction that has enough. What an extension replaced or removed with a `context_edit` does not come back.
- When the kept request is the only thing to summarize, nothing is compacted.
- The results of tools that the model has not seen yet are kept, also if they are longer than `keepRecentTokens`. Only if the provider refused them as too long can they go into the summary.

`compaction` in `~/.ppi/settings.json`, or in the settings of a project, decides when this happens, as in `"compaction": { "thresholdPercent": 70, "modelOverrides": { "my-service/big-model": { "thresholdPercent": 60 } } }`:

- `thresholdPercent` compacts once the context is fuller than this part of the `contextWindow`. It is a number above 0 and below 100. If it is set, `reserveTokens` does not decide.
- `reserveTokens` compacts when less than this is left. The default is 16384, but at most half of the `contextWindow`. That is also used if the number is not smaller than the `contextWindow`.
- `keepRecentTokens` is about how much stays word for word. The default is 20000. It is at most half of the tokens at which the conversation is compacted, or that would happen again before every answer.
- `modelOverrides` has other values of these three for single models, by `provider/model`. What it leaves out is as for all models.
- `"enabled": false` turns off what happens by itself, for all models. `/compact` still works. A request that the provider refuses because the conversation is too long then fails.

If the `contextWindow` of a model is not known, `ppi` compacts only when the provider refuses, whatever the settings say. If its prices are known, there is no warning about that. Set it in the entry of the model in `models`.

## Ctrl-C

Ctrl-C stops the agent and its [sub-agents](built-in-extensions.md#sub-agents), also while it waits to try again, and in a conversation you can go on typing. For a second after the agent has stopped, Ctrl-C does nothing there, so that one press too many neither clears your text nor ends `ppi`. Tools get two seconds to clean up, and the session then holds the answer so far and a result for every call, so that it can be continued. A second Ctrl-C does not wait for them. Only a change to a file that has begun gets up to five seconds more. If it hangs even then, the session says that it may still take effect. A process that a command started in a session of its own, for example with `setsid`, is not stopped.

## JSON mode

```sh
ppi --mode json --tools read,bash --append-system-prompt "Only report, change nothing." "Find the bug"
```

`--mode json` answers one prompt, like `-p`. The first line of stdout is the header of the session, with its `id`, and every other line one event, in pi's format: `message_end` has a whole message, and `message_update` the next piece of the text. An event can come on a line of many megabytes. Warnings and errors go to stderr. As with `-p`, the exit status is 1 if there is no complete answer. When a failed request is sent again, `agent_end` has `willRetry`, and `auto_retry_start` and `auto_retry_end` tell of it. `agent_settled` ends the work of the agent, but messages that extensions add while the session closes still follow, for example that a background job was stopped.

- `--tools` allows only the tools that it names, those of extensions as well, and `--no-tools` none. Extensions cannot turn on others. It is no sandbox: `bash` can also write files, and an extension can do anything.
- `--append-system-prompt` adds text to the system prompt, and can be repeated. It does not read files, so use `"$(cat rules.md)"` for one.

The session does not remember these two: give them again when you continue it.
