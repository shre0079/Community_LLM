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
| `agent.py` | The app on each machine |
| `gateway.py` | Runs chats, saves every token, moves chats when a machine is lost |
| `manager.py` | The manager app: accepts members, builds lines, serves the screens |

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
2. **Two copies** whenever two fit. A working line is never disturbed to improve the plan.
3. **The lead holds the last layers**, so each token crosses the network once per helper and carries about 8 KB. llama.cpp's default returns every word's score (about 600 KB).
4. **Every token is saved** on the manager before the member sees it. If a line fails, another line continues from the saved tokens.
5. **A lost helper stops its lead too.** llama.cpp aborts when an RPC peer vanishes. The lead's agent reports the line as failed and the manager builds a new one from the machines left.
6. **Files are pinned.** Engine builds and models are checked against a SHA-256 before use.

## Known gaps in llama.cpp this design works around

- `ggml-rpc-server` has no login. It listens on `127.0.0.1` only; the tunnel checks certificates.
- Streamed replies skip the token IDs of half-finished characters (common in Hindi and emoji). `tokens_predicted` jumps when that happens, so the gateway re-tokenises that piece of text.
