# Private GPU pool: design

A team pools its own machines to host one open model. The manager picks the model and accepts machines. Only accepted machines can serve it or use it. Built for a private network, best on cable.

## Parts

| File | Job |
|---|---|
| `ca.py` | The pool's certificate authority: keys, certificates, TLS settings, pairing codes |
| `tunnel.py` | Encrypted links between machines, so engine ports never leave `127.0.0.1` |
| `store.py` | The manager's records: members, chats, settings, activity |
| `gguf.py` | Reads a model file's header: layers, sizes, chat memory |
| `planner.py` | Decides which machines hold which layers |
| `catalog.py` | Suggested models, and which file of a model suits this pool |
| `hardware.py` | What this machine has: GPUs, memory, cable or Wi-Fi, power |
| `engine.py` | Fetches the pinned llama.cpp build and runs it |
| **On each machine** | |
| `agent.py` | The machine app: joins, reports how the machine is doing, stays connected |
| `worker.py` | Runs the engines and links the manager asks for |
| `member_api.py` | The chat screen and the OpenAI-style API for programs on that computer |
| `thinking.py` | Tells a model's thinking from its answer |
| `awake.py` | Keeps the computer awake while it serves |
| **On the manager's computer** | |
| `manager.py` | The manager app: members, models, state |
| `door.py` | The encrypted port: joining, certificates, machine links, the model file, chats |
| `manager_api.py` | The manager's screen API |
| `lines.py` | Builds lines, and replaces them as machines come and go |
| `desk.py` | Gives each chat a seat on the line that will finish it soonest |
| `gateway.py` | Runs chats, saves every token, moves chats when a machine is lost |
| `engine_client.py` | Talks to one line's `llama-server` |
| **Both** | |
| `wire.py` | Questions and answers between the manager and a machine |
| `screen.py` | Serves a screen to its own computer only, and the encrypted port |
| `gate.py` | Limits how many connections one address can hold |
| `backup.py` | Encrypted backup of the manager's records |

## Words

- **Member**: a machine that asked to join. `pending`, `accepted`, `refused` or `removed`.
- **Line**: one or more machines that together hold a whole copy of the model.
- **Lead**: the machine in a line that runs `llama-server` and holds the last layers.
- **Helper**: any other machine in a line. It runs `ggml-rpc-server`.

## Ports

| Where | Address | Who can connect |
|---|---|---|
| Manager | `0.0.0.0:7443` TLS 1.3 | `/ca`, `/join`, `/renew` for anyone; everything else needs a valid certificate |
| Manager screen | `127.0.0.1:7400` | A browser on the manager's own computer, with the token printed at start |
| Machine, links | `0.0.0.0:7444` TLS 1.3 | Accepted machines named in the current plan, and the manager |
| Machine, member screen and API | `127.0.0.1:7500` | Programs on that computer |
| Engines | `127.0.0.1`, random port | Programs on that computer |

## Rules

1. **Placement.** Keep the whole model in GPU memory by grouping cabled machines, at most 4 per line, fastest memory first. A machine may use system memory only when it works alone. Wi-Fi machines never join a group. An extra machine must make replies at least 5% faster.
2. **Two copies** whenever two fit without making replies more than 2× slower, and one more each time people wait over 10 seconds for a seat. One copy on fast machines beats two on slow ones; the limit is `SLOWER_FOR_A_COPY` in `planner.py`. A working line is never disturbed to improve the plan.
3. **The lead holds the last layers**, so each token crosses the network once per helper and carries about 8 KB. llama.cpp's default returns every word's score (about 600 KB).
4. **Every token is saved** on the manager before the member sees it. If a line fails, another line continues from the saved tokens.
5. **A lost helper stops its lead too.** llama.cpp aborts when an RPC peer vanishes. The lead's agent reports the line as failed and the manager builds a new one from the machines left.
6. **Files are pinned.** Engine builds and models are checked against a SHA-256 before use.
7. **A machine rests** while its owner turned sharing off, it runs on battery, or another program needs the memory. Its chats move first, for at most 60 seconds.
8. **Private chats** only go to lines where the manager marked every machine as trusted. Whoever owns a machine that answers a chat could read that chat.
9. **An engine builds on what it has read** only for the same member. Otherwise a quick first word would tell one member what another has written.
10. **Engines are not believed.** They run on other people's machines, so the manager checks every number and size they send. One that hangs is replaced.

## How a reply travels

1. A program sends an OpenAI-style request to `127.0.0.1:7500` on its own computer.
2. The machine app sends it to the manager over TLS. The manager turns it into tokens, saves them, and picks a line.
3. The line's `llama-server` streams tokens back through the tunnel. The manager saves each one, then passes the text on.
4. If the line is lost, the manager sends all tokens so far to another line. If the manager is lost, the machine app asks for the rest (`/resume`) once it is back.

Replies with a grammar or JSON schema are written again from the start on the new line, with the same seed, and the part already shown is skipped. Requests with tools use `llama-server`'s own chat format and can only start again if nothing was shown yet.

## Not in this version

- The engine runs as the same user as the app, without a sandbox.
- The manager screen has one token and no second sign-in step.
- Chats move by reading the saved tokens again. Saving the engine's memory would make moving long chats faster.
- The apps do not update themselves.
- When the manager app restarts, machines load the model again.
- Thinking is told from the answer only for models that mark it with `<think>`. gpt-oss and Gemma use other marks, so theirs shows as part of the answer.

## Known gaps in llama.cpp this design works around

- `ggml-rpc-server` has no login. It listens on `127.0.0.1` only; the tunnel checks certificates.
- Streamed replies skip the token IDs of half-finished characters (common in Hindi and emoji). `tokens_predicted` jumps when that happens, so the gateway re-tokenises that piece of text.
