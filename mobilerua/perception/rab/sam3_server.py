"""Optional SAM3 RGB segmentation worker; deploy separately from the simulator."""
import argparse
import base64
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import numpy as np
from PIL import Image
from mobilerua.perception.rab.sam3 import LocalSam3


class Worker:
    def __init__(self,root,checkpoint,logs):
        self.root=Path(root).resolve();self.checkpoint=Path(checkpoint).resolve()
        if not self.checkpoint.is_file():raise ValueError('Supply a local SAM3 checkpoint')
        self.logs=Path(logs).resolve();self.logs.relative_to(self.root)
        self.logs.mkdir(parents=True,exist_ok=True)
        self.status='loading';self.error=None;self.lock=threading.Lock()
        self.metadata=dict(model='SAM3',server_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            physical_visible_device=os.environ.get('CUDA_VISIBLE_DEVICES'))

    def path(self,value,*,output=False):
        path=Path(value)
        if not path.is_absolute():raise ValueError('Absolute shared-filesystem paths required')
        candidates=[path];aliases=os.environ.get('HARNESS_MOUNT_ALIASES','').split(os.pathsep)
        for prefix in filter(None,aliases):
            if str(path).startswith(prefix+'/'):
                candidates.extend(Path(alias+str(path)[len(prefix):])for alias in aliases if alias)
        for candidate in candidates:
            candidate=candidate.resolve()
            if self.root in candidate.parents and (output or candidate.is_file()):return candidate
        raise ValueError('Path outside repository or input does not exist')

    def load(self):
        try:
            digest=hashlib.sha256()
            with self.checkpoint.open('rb')as stream:
                for block in iter(lambda:stream.read(16*1024*1024),b''):digest.update(block)
            self.model=LocalSam3(str(self.checkpoint))
            try:version=importlib.metadata.version('sam3')
            except importlib.metadata.PackageNotFoundError:version='unpackaged; record environment source revision separately'
            self.metadata.update(checkpoint_sha256=digest.hexdigest(),sam3_version=version)
            self.status='ready'
        except Exception as error:
            self.status='failed';self.error=type(error).__name__+': '+str(error)
            (self.logs/'load_error.log').write_text(traceback.format_exc())

    def health(self):return dict(status=self.status,error=self.error,**self.metadata)

    def segment(self,payload):
        if self.status!='ready':raise RuntimeError('SAM3 is not ready: '+self.status)
        inline='image_base64' in payload
        if inline:
            request_dir=self.logs/'captures'/uuid.uuid4().hex
            request_dir.mkdir(parents=True)
            image=request_dir/'input.png';output=request_dir/'mask.npy'
            image.write_bytes(base64.b64decode(payload['image_base64'],validate=True))
        else:
            image=self.path(payload['image']);output=self.path(payload['output_path'],output=True)
        if output.suffix!='.npy'or output.exists():raise ValueError('Fresh NPY output required')
        with Image.open(image)as picture:
            if picture.width*picture.height>16000000:raise ValueError('RGB image too large')
            pixels=np.asarray(picture.convert('RGB')).copy()
        sha=hashlib.sha256(image.read_bytes()).hexdigest();began=time.monotonic()
        with self.lock:
            result=self.model.segment(pixels,text_prompt=payload.get('text_prompt'),
                point=payload.get('point'),min_score=payload.get('min_score',.2))
            reply=dict(**self.metadata,found=result.found,score=result.score,reason=result.reason,
                input_sha256=sha,inference_seconds=time.monotonic()-began)
            if result.found:
                mask=np.asarray(result.mask)
                if mask.shape!=pixels.shape[:2]or mask.dtype!=np.bool_:raise ValueError('SAM3 output does not match RGB')
                output.parent.mkdir(parents=True,exist_ok=True)
                with output.open('xb')as stream:np.save(stream,mask,allow_pickle=False)
                if inline:
                    reply['mask_base64']=base64.b64encode(output.read_bytes()).decode('ascii')
                else:
                    # Return the caller's shared-mount spelling.
                    reply['mask_path']=payload['output_path']
            record={k:v for k,v in reply.items() if k!='mask_base64'}
            record.update(transport='inline' if inline else 'shared_path',image=str(image),output=str(output))
            with(self.logs/'requests.jsonl').open('a')as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
            return reply


def serve(worker,host,port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,value):
            body=json.dumps(value,allow_nan=False).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
        def do_GET(self):self.reply(200,worker.health())if self.path=='/health'else self.reply(404,dict(error='not_found'))
        def do_POST(self):
            try:
                length=int(self.headers.get('Content-Length',0))
                if self.path!='/segment'or not 0<length<=24*1024*1024:raise ValueError('Invalid segmentation request')
                self.reply(200,worker.segment(json.loads(self.rfile.read(length))))
            except Exception as error:
                self.reply(400,dict(error=type(error).__name__+': '+str(error)))
    threading.Thread(target=worker.load,daemon=True).start()
    server=ThreadingHTTPServer((host,port),Handler)
    try:server.serve_forever()
    finally:server.server_close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--log-dir',type=Path,required=True)
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args();serve(Worker(args.source_root,args.checkpoint,args.log_dir),args.host,args.port)


if __name__=='__main__':main()
