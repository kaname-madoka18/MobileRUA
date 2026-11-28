"""Simulation-only bridge; every request reaches the native host exactly once."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from mobilerua.sim.rab.namespace import command
from mobilerua.transport.rab.broker import serve_http
from mobilerua.transport.rab.transport import write_new, wait_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployment', required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.deployment.read_text())
    root = Path(cfg['source_root'])
    folder = Path(cfg['transport'])
    folder.mkdir(parents=True, exist_ok=True)
    argv = command(cfg, [cfg['python'], '-P', '-B', str(root/'mobilerua/sim/rab/native_worker.py'),
                         'worker', '--deployment', str(args.deployment)])
    (folder/'worker_argv.json').write_text(json.dumps(argv, indent=2)+'\n')
    child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                             bufsize=1, stderr=sys.stderr)
    def receive():
        while True:
            line = child.stdout.readline()
            if not line:
                raise RuntimeError('Native pipe closed before protocol response')
            try:
                value = json.loads(line)
            except ValueError:
                sys.stderr.write(line)
                continue
            if isinstance(value, dict) and value.get('op') in ('ready', 'result', 'closed'):
                return value
            sys.stderr.write(line)
    digest = None
    number = 0
    def exchange(request):
        nonlocal digest,number
        number+=1
        encoded=json.dumps(request['request'],sort_keys=True,allow_nan=False).encode()
        digest=request['sha256']
        if hashlib.sha256(encoded).hexdigest()!=digest:raise RuntimeError('Request hash mismatch')
        child.stdin.write(json.dumps(request['request'],allow_nan=False)+'\n');child.stdin.flush()
        reply=receive()
        if reply['op']=='closed':
            child.stdin.close();reply['transport_exit_code']=child.wait(timeout=60)
        value=dict(sha256=digest,response=reply)
        write_new(folder/f'{number:06d}.response.json',value)
        digest=None
        return value
    try:
        ready = receive()
        if ready.get('op') != 'ready':
            raise RuntimeError('Expected native ready')
        write_new(folder/'ready.json', ready)
        if cfg.get('transport_port'):
            serve_http(('127.0.0.1',int(cfg['transport_port'])),ready,exchange)
            return child.returncode
        while True:
            request=wait_json(folder/f'{number+1:06d}.request.json',cfg['request_timeout_s'])
            reply=exchange(request)
            if reply['response']['op']=='closed':
                return child.returncode
    except BaseException as error:
        if digest is not None:
            write_new(folder/f'{number:06d}.response.json',
                      dict(sha256=digest, error=type(error).__name__))
        raise
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == '__main__':
    raise SystemExit(main())
