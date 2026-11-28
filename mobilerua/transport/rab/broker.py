"""Sequential transport for one native episode."""
import hashlib
import json
from http.server import BaseHTTPRequestHandler, HTTPServer


def serve_http(address,ready,exchange,*,capabilities=None):
    """One sequential native owner; duplicate/out-of-order POSTs never execute."""
    expected=1
    closed=False
    faults=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,value):
            data=json.dumps(value,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)));self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            if self.path == '/ready':
                self.reply(200, ready)
            elif self.path == '/capabilities' and capabilities is not None:
                self.reply(200, capabilities)
            else:
                self.reply(404, {'error': 'unknown endpoint'})
        def do_POST(self):
            nonlocal expected,closed
            length=int(self.headers.get('Content-Length',0))
            if self.path!='/exchange'or not 0<length<=8*1024*1024:
                self.reply(400,dict(error='Invalid native request'));return
            value=json.loads(self.rfile.read(length))
            digest=hashlib.sha256(json.dumps(value['request'],sort_keys=True,allow_nan=False).encode()).hexdigest()
            if value.get('sequence')!=expected or value.get('sha256')!=digest:
                self.reply(409,dict(error='Native sequence or request identity differs'));return
            expected+=1
            # Claim before the native call. Any exception closes this owner;
            # a valid request can never be submitted twice after uncertainty.
            closed=True
            try:result=exchange(value)
            except BaseException as error:
                faults.append(error)
                raise
            closed=result.get('response',{}).get('op')=='closed'
            self.reply(200,result)
    with HTTPServer(address,Handler)as server:
        while not closed:
            server.handle_request()
            if faults:raise faults[0]
