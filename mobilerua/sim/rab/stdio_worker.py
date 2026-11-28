"""Expose one official RAB JSONL worker to the primitive controller."""
import json
import subprocess
import sys

from mobilerua.transport.rab.broker import serve_http


def receive(stream):
    for line in stream:
        try:
            value = json.loads(line)
        except ValueError:
            value = None
        if isinstance(value, dict) and value.get("op") in {"ready", "result", "closed"}:
            return value
        sys.stderr.write(line)
    raise RuntimeError("Native worker exited before its next protocol response")


def serve_worker(command, port):
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             text=True, encoding="utf-8", bufsize=1)
    try:
        ready = receive(child.stdout)
        if ready.get("op") != "ready":
            raise ValueError("The first native message must be ready")

        def exchange(envelope):
            child.stdin.write(json.dumps(envelope["request"], allow_nan=False) + "\n")
            child.stdin.flush()
            reply = receive(child.stdout)
            if reply["op"] == "closed":
                child.stdin.close()
                # Drain any owner shutdown output before waiting on its exit.
                for line in child.stdout:
                    sys.stderr.write(line)
                reply["transport_exit_code"] = child.wait()
            return {"sha256": envelope["sha256"], "response": reply}

        serve_http(("127.0.0.1", port), ready, exchange)
        return child.wait()
    finally:
        child.stdin.close()
        child.stdout.close()
        if child.poll() is None:
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
