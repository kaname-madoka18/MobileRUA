"""Run the frozen RobotAgentBench policy with a native RobotAgentBench worker."""
import argparse
import json
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parents[3]
MODEL = "gpt-6.2-sol"
EFFORT = "medium"
WORKER = "http://127.0.0.1:8059"
CONTROLLER = "http://127.0.0.1:8060"


def run_folder(path, endpoint, family, *, remote, timeout):
    from mobilerua.transport.rab.files import write_json

    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    transport = path / "transport"
    transport.mkdir()
    write_json(path / "deployment.local.json", {
        "transport": str(transport),
        "transport_endpoint": endpoint,
        "transport_timeout_s": timeout,
        "family": family,
        "remote_controller": remote,
        "robot_calibration": str(Path(__file__).resolve().parents[2] / "robots/agibot_g1/assets/robot_calibration.json"),
    })
    return path


def serve_controller(args):
    from mobilerua.envs.rab.executor import Executor
    from mobilerua.transport.rab.broker import serve_http
    from mobilerua.transport.rab.controller_rpc import Controller
    from mobilerua.runtime.rab.session import Session

    path = run_folder(args.run, args.worker, args.family, remote=False, timeout=args.timeout)
    session = Session(path)
    try:
        controller = Controller(session, Executor(session, args.sam_endpoint))
        capabilities = {"family": args.family, "segmentation": bool(args.sam_endpoint)}
        serve_http(("127.0.0.1", args.port), controller.ready(), controller.exchange,
                   capabilities=capabilities)
    finally:
        if not session.state["closed"] and session.transport.state["pending"] is None:
            session.exchange({"op": "close"})


def run_agent(args):
    from mobilerua.policies.rab.codex import run
    from mobilerua.runtime.rab.session import Session

    endpoint = args.controller.rstrip("/")
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with http.open(endpoint + "/capabilities", timeout=15) as response:
        capabilities = json.load(response)
    path = run_folder(args.run, endpoint, capabilities["family"], remote=True, timeout=args.timeout)
    (path / "wait_feedback.enabled").touch()
    # The remote executor makes the SAM3 call. The policy uses its availability
    # to select the tool schema, without needing the inference host's address.
    try:
        return run(path, model=args.model, effort=EFFORT, codex_executable=args.codex,
                   sam_endpoint=endpoint if capabilities["segmentation"] else None,
                   max_decisions=0, wall_seconds=None)
    except BaseException:
        # Codex may exit during startup, before the policy enters its own cleanup.
        if (path / "session.json").is_file():
            session = Session(path)
            if not session.state["closed"] and session.transport.state["pending"] is None:
                session.exchange({"op": "close"})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker", help="Expose a native JSONL worker on loopback")
    worker.add_argument("--port", type=int, default=8059)
    worker.add_argument("native_command", nargs=argparse.REMAINDER,
                        metavar="-- NATIVE_COMMAND ...", help="Official worker command and arguments")
    controller = commands.add_parser("controller", help="Serve native RAB robot primitives on loopback")
    controller.add_argument("--worker", default=WORKER)
    controller.add_argument("--port", type=int, default=8060)
    controller.add_argument("--family", choices=("room", "cloth", "atomic_coffee", "failure_recovery"),
                            default="room", help="The official worker family; cloth uses a fixed base")
    controller.add_argument("--sam-endpoint", help="URL of the separate SAM3 server")
    agent = commands.add_parser("agent", help="Run Codex policy agent with medium reasoning")
    agent.add_argument("--controller", default=CONTROLLER)
    agent.add_argument("--codex", default="codex", help="Codex App Server executable")
    agent.add_argument("--model", default=MODEL, help="Model slug for Codex App Server")
    for sub, timeout in ((controller, 2700), (agent, 5400)):
        sub.add_argument("--run", type=Path, required=True, help="Fresh output directory")
        sub.add_argument("--timeout", type=int, default=timeout,
                         help="Transport timeout per exchange in seconds (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.command == "worker":
        from mobilerua.sim.rab.stdio_worker import serve_worker
        command = args.native_command
        if command[:1] == ["--"]:
            command = command[1:]
        if not command:
            worker.error("Supply the native worker command after --")
        return serve_worker(command, args.port)
    if args.command == "controller":
        return serve_controller(args)
    return run_agent(args)


if __name__ == "__main__":
    raise SystemExit(main())
