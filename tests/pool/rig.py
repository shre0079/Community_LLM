"""Runs a whole pool on this computer: one manager and several machines, each a separate program."""
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).parents[2]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait(what: str, check, timeout: float = 60, every: float = 0.1):
    end = time.time() + timeout
    while time.time() < end:
        value = check()
        if value:
            return value
        time.sleep(every)
    raise AssertionError(f"gave up waiting for {what}")


class App:
    def __init__(self, folder: Path, *args: str):
        self.args, self.folder = args, folder
        folder.mkdir(parents=True, exist_ok=True)
        self.log = folder / "output.log"
        self.start()

    def start(self, *args: str):
        self.args = args or self.args
        self.printed_before = self.log.stat().st_size if self.log.exists() else 0
        self.out = open(self.log, "a")
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-m", "pool", *self.args], cwd=ROOT, stdout=self.out, stderr=subprocess.STDOUT,
            env={**os.environ, "LLAMA_ARG_THREADS": "1"},  # all these machines share one real processor
        )

    def printed(self, pattern: str) -> str:
        def look():
            text = self.log.read_bytes()[self.printed_before:].decode()
            if self.process.poll() is not None:
                raise AssertionError(f"{self.args[0]} stopped:\n{text[-3000:]}")
            found = re.findall(pattern, text)
            return found and found[-1]

        return wait(f"{pattern!r} from {self.args[0]}", look, 30)

    def family(self) -> list[psutil.Process]:
        try:
            me = psutil.Process(self.process.pid)
            return [me, *me.children(recursive=True)]
        except psutil.NoSuchProcess:
            return []

    def vanish(self):
        """As if someone pulled the plug: nothing gets to say goodbye."""
        for p in self.family():
            try:
                p.send_signal(signal.SIGKILL)
            except psutil.NoSuchProcess:
                pass
        self.process.wait()

    def freeze(self):
        for p in self.family():
            p.suspend()

    def thaw(self):
        for p in self.family():
            p.resume()

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(15)
            except subprocess.TimeoutExpired:
                self.vanish()
        self.out.close()


class Manager(App):
    def __init__(self, folder: Path):
        self.port, self.ui = free_port(), free_port()
        super().__init__(
            folder, "manager", "--dir", str(folder / "data"), "--address", "127.0.0.1",
            "--port", str(self.port), "--ui-port", str(self.ui), "--name", "Lab",
        )
        self.login()

    def login(self):
        self.token = self.printed(rf"http://127\.0\.0\.1:{self.ui}/#(\S+)")
        self.link = self.printed(r"pool://\S+")
        self.cookie = None

        def sign_in():
            try:
                status, _, headers = self.raw("POST", "/api/login", {"token": self.token})
            except OSError:
                return False
            self.cookie = headers["Set-Cookie"].split(";")[0]
            return status == 200

        wait("the manager screen", sign_in)

    def raw(self, method, path, body=None, headers=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.ui}{path}", method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-Pool": "1", **({"Cookie": self.cookie} if self.cookie else {}), **(headers or {})},
        )
        with urllib.request.urlopen(request, timeout=60) as r:
            return r.status, r.read(), r.headers

    def get(self, path):
        return json.loads(self.raw("GET", path)[1])

    def post(self, path, **body):
        return json.loads(self.raw("POST", path, body)[1] or b"{}")

    @property
    def state(self):
        return self.get("/api/state")

    def member(self, name):
        return next((m for m in self.state["members"] if m["name"] == name), None)

    def accept(self, *names):
        for name in names:
            pending = wait(f"{name} to ask to join", lambda: next((p for p in self.state["pending"] if p["name"] == name), None))
            self.post("/api/accept", id=pending["id"])
        for name in names:
            wait(f"{name} to come online", lambda: (self.member(name) or {}).get("online"))

    def lines(self, state="ready"):
        return [x for x in self.state["lines"] if x["state"] == state]

    def ready(self, count: int, timeout=60):
        def check():
            if (self.state["model"] or {}).get("state") == "failed":
                raise AssertionError(f"model failed: {self.state['model']}\n{self.state['events'][:8]}")
            return len(self.lines()) == count and self.lines()

        return wait(f"{count} ready line(s)", check, timeout)


def hardware(gb: float, bandwidth: float = 50, link: str = "wired") -> dict:
    """A pretend machine. The engine really runs on this computer's processor; only the size is made up."""
    size = int(gb * 1e9)
    return {
        "os": "Linux", "cpu": "test", "ram_total": size, "ram_free": size, "ram_bandwidth": bandwidth, "shared": True,
        "devices": [{"name": "CPU", "kind": "cpu", "total": size, "free": size, "bandwidth": bandwidth}],
        "link": link, "mbps": 1000, "plugged": True, "disk_free": int(100e9),
    }


class Machine(App):
    def __init__(self, folder: Path, link: str, name: str, spec: dict):
        self.port, self.ui, self.name = free_port(), free_port(), name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "hardware.json").write_text(json.dumps(spec))
        self.common = [
            "--dir", str(folder / "data"), "--port", str(self.port), "--ui-port", str(self.ui),
            "--hardware", str(folder / "hardware.json"),
        ]
        super().__init__(folder, "join", link, "--name", name, *self.common)

    def restart(self):
        self.start("run", *self.common)
        self.printed("This machine's screen")

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.ui}{path}", timeout=10) as r:
            return json.loads(r.read())

    def post(self, path, body, headers=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.ui}{path}", json.dumps(body).encode(),
            {"Content-Type": "application/json", "X-Pool": "1", **(headers or {})},
        )
        return urllib.request.urlopen(request, timeout=90)

    def refused(self) -> int:
        """The status code this machine gets when it tries to chat."""
        try:
            self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).read()
            return 200
        except urllib.error.HTTPError as e:
            return e.code

    def chat(self, text: str, tokens: int = 400, on_text=None, **extra) -> str:
        """Streams a reply. on_text(reply_so_far) runs after every piece."""
        reply = ""
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0, "stream": True, **extra}
        with self.post("/v1/chat/completions", body) as r:
            for line in r:
                if not line.startswith(b"data: ") or b"[DONE]" in line:
                    continue
                piece = json.loads(line[6:])
                assert "error" not in piece, piece
                for choice in piece["choices"]:
                    reply += choice["delta"].get("content") or ""
                if on_text:
                    on_text(reply)
        return reply
