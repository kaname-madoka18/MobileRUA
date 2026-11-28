"""Identity-bound single-flight transport with immutable request/ACK journals."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, allow_nan=False)
    temp = path.with_name('.'+path.name+'.pending')
    with temp.open('x') as stream:
        stream.write(data+'\n')
    # Only one owner creates this identity. Never replace an existing request.
    import os
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


def wait_json(path, timeout):
    import errno
    import os
    path = Path(path)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with os.scandir(path.parent) as entries:
                for _ in entries:
                    pass
        except OSError:
            pass
        if path.is_file():
            try:
                return json.loads(path.read_text())
            except OSError as error:
                if error.errno != errno.ESTALE:
                    raise
        time.sleep(.05)
    raise TimeoutError('Timed out waiting for ' + str(path))


class NativeTransport:
    def __init__(self, directory, timeout=900, endpoint=None):
        self.directory, self.timeout = Path(directory), timeout
        self.endpoint=endpoint.rstrip('/')if endpoint else None
        self.http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.state_path = self.directory/'client_state.json'
        self.state = (json.loads(self.state_path.read_text()) if self.state_path.exists()
                      else dict(sequence=0, pending=None))

    def read(self):
        if self.endpoint:
            deadline=time.monotonic()+self.timeout
            while time.monotonic()<deadline:
                try:return self._http('/ready')
                except OSError:time.sleep(.2)
            raise TimeoutError('Native HTTP owner did not become ready')
        return wait_json(self.directory/'ready.json', self.timeout)

    def _http(self,path,value=None):
        from mobilerua.runtime.rab.timing import append
        began=time.monotonic()
        data=None if value is None else json.dumps(value,allow_nan=False).encode()
        metric=dict(operation=value['request']['op'] if value and 'request' in value else path,
                    sequence=value.get('sequence') if value else None,
                    request_bytes=len(data) if data else 0,encode_s=time.monotonic()-began,
                    status='failed')
        request=urllib.request.Request(self.endpoint+path,data=data,
            headers={'Content-Type':'application/json'})
        started=time.monotonic()
        try:
            with self.http.open(request,timeout=self.timeout)as response:
                raw=response.read()
            metric.update(roundtrip_s=time.monotonic()-started,response_bytes=len(raw))
            decoded=time.monotonic()
            result=json.loads(raw)
            metric.update(decode_s=time.monotonic()-decoded,status='completed')
            server=result.get('telemetry',{}).get('controller_processing_s')
            if server is not None:
                metric.update(controller_processing_s=server,
                              overhead_s=max(0.,metric['roundtrip_s']-server))
            images=result.get('response',result).get('observation',{}).get('images',{})
            metric.update(image_count=len(images),
                          image_base64_bytes=sum(len(v) for v in images.values() if isinstance(v,str)))
            return result
        except BaseException as error:
            metric['error_type']=type(error).__name__
            raise
        finally:
            metric.setdefault('roundtrip_s',time.monotonic()-started)
            append(self.directory/'http-timings.jsonl',metric)

    def exchange(self, request):
        if self.state['pending'] is not None:
            raise RuntimeError('Previous native outcome is uncertain; no replay or replacement')
        number = self.state['sequence']+1
        encoded = json.dumps(request, sort_keys=True, allow_nan=False).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        self.state.update(sequence=number, pending=digest)
        self._save()
        write_new(self.directory/f'{number:06d}.request.json', dict(sha256=digest, request=request))
        # A mutating HTTP request is sent exactly once. A lost response leaves
        # pending intact, even if the owner already journalled its ACK.
        result=(self._http('/exchange',dict(sequence=number,sha256=digest,request=request))
            if self.endpoint else wait_json(self.directory/f'{number:06d}.response.json',self.timeout))
        # A remote client has its own journal; shared-NAS clients already see
        # the broker's response file. Preserve the received ACK before auditing.
        reply_path=self.directory/f'{number:06d}.response.json'
        if self.endpoint and not reply_path.exists():
            write_new(reply_path,result)
        if result.get('sha256') != digest:
            raise RuntimeError('Native acknowledgement identity mismatch')
        if 'error' in result:
            raise RuntimeError('Native worker faulted: '+result['error'])
        self.state['pending'] = None
        self._save()
        return result['response']

    def _save(self):
        temp = self.state_path.with_suffix('.next')
        temp.write_text(json.dumps(self.state)+'\n')
        temp.replace(self.state_path)
