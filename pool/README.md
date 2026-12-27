# Private GPU pool

Run one open model on your team's own machines. You choose the model and accept the machines. Only accepted machines can run it or use it.

Works with NVIDIA cards (4 GB and up), Macs with Apple chips, and computers with built-in graphics, mixed together. Best on cable: machines on Wi-Fi can hold a whole copy of a model, but never share one.

## Set up every computer

You need Python 3.10 or newer.

```
git clone https://github.com/shre0079/Community_LLM
cd Community_LLM
python -m venv .venv
.venv/bin/pip install -r pool/requirements.txt
```

On Windows, write `.venv\Scripts\pip` and `.venv\Scripts\python` instead of `.venv/bin/...`.

## The manager

Pick a computer that stays on. It does not need a GPU, but needs disk space for the model.

```
.venv/bin/python -m pool manager --name "Our lab"
```

1. Open the address it prints. It works only on that computer.
2. Send the join link to your team.
3. When a machine asks to join, compare its code with the one on its owner's screen, then accept it.
4. Choose a model. Each file shows how much GPU memory it needs, how many copies fit, and the expected speed. The recommended one is marked.

## Everyone else

```
.venv/bin/python -m pool join pool://...
```

Tell the manager your code. Once accepted, chat at http://127.0.0.1:7500. Apps that accept an "OpenAI compatible" address can use `http://127.0.0.1:7500/v1`.

Next time, start it with `.venv/bin/python -m pool run`. The manager's computer can join too: run both commands there.

## If something does not connect

| Computer | Must accept connections on |
|---|---|
| Manager | TCP 7443 |
| Every machine | TCP 7444 |

Allow Python on private networks when the firewall asks. The manager screen says which machine it cannot reach. All traffic on these ports is encrypted, and machines that are not in the pool are turned away.

## Good to know

- **A machine leaves during a reply:** the reply goes on elsewhere. If no other copy fits, it waits until one does.
- **Someone needs their GPU back:** turn off "Share this machine" on its screen. That computer can still chat.
- **Who can read chats:** the manager's computer, and the owners of the machines that answer. Turn on "Private chat" to use only machines the manager marked as trusted. Saved chats are encrypted and deleted after a day.
- **Back up the manager:** `python -m pool backup pool.backup`, and on a new computer `python -m pool restore pool.backup`.

How it works inside: [DESIGN.md](DESIGN.md). Tests: `pip install -r tests/pool/requirements.txt`, then `POOL_ENGINE_DIR=<folder with llama.cpp> python -m pytest tests/pool`.
