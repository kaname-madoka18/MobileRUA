"""Read actual archived replies without cross-mount negative lookup delays."""
import json
from pathlib import Path
from urllib.parse import urlencode, urlparse, parse_qs
from urllib.request import Request, build_opener, ProxyHandler
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from threading import Thread


class ReplyReader:
    def __init__(self, directory):
        self.directory = Path(directory)
        config = self.directory/'run_config.json'
        data = json.loads(config.read_text()) if config.exists() else {}
        self.url = data.get('broker_result_url')
        self.opener = build_opener(ProxyHandler({}))

    def read(self, path):
        path = Path(path)
        if self.url:
            relative = path.relative_to(self.directory.parents[2]).as_posix()
            query = urlencode({'file': relative})
            with self.opener.open(Request(self.url+'/result?'+query), timeout=5) as reply:
                body = json.load(reply)
            return None if body.get('status') == 'pending' else body
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            return None


def start_reply_server(run, host, port):
    run = Path(run).resolve()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):pass
        def do_GET(self):
            parsed = urlparse(self.path)
            relative = parse_qs(parsed.query).get('file', [''])[0]
            path = (run/relative).resolve()
            valid = (parsed.path == '/result' and path.is_relative_to(run)
                     and path.name.endswith('.response.json')
                     and len(path.relative_to(run).parts) == 6
                     and path.relative_to(run).parts[0] == 'tasks'
                     and path.relative_to(run).parts[3] == 'requests')
            if not valid:
                self.send_error(403)
                return
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                data = b'{"status":"pending"}'
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(data)
    server = ThreadingHTTPServer((host, port), Handler)
    Thread(target=server.serve_forever, daemon=True, name='archived-reply-reader').start()
    return server
