"""Optional remote SAM3 segmentation; RGB and masks only, no depth transport."""
from pathlib import Path
import base64
import hashlib
import io
import numpy as np
import requests


class SegmentationClient:
    def __init__(self,endpoint,timeout=180,transport='inline'):
        self.endpoint=endpoint.rstrip('/');self.timeout=timeout
        self.transport=transport
        self.http=requests.Session();self.http.trust_env=False

    def segment(self,image,output,*,text_prompt=None,point=None,min_score=.2):
        image=Path(image).resolve();output=Path(output).resolve()
        raw=image.read_bytes()
        payload=dict(text_prompt=text_prompt,point=point,min_score=min_score)
        if self.transport=='inline':payload['image_base64']=base64.b64encode(raw).decode('ascii')
        elif self.transport=='shared_path':payload.update(image=str(image),output_path=str(output))
        else:raise ValueError('Expected inline or shared_path SAM3 transport')
        response=self.http.post(self.endpoint+'/segment',json=payload,timeout=self.timeout)
        if not response.ok:raise ValueError('SAM3 service: '+str(response.json().get('error',response.status_code)))
        result=response.json()
        if result.get('model')!='SAM3'or result.get('input_sha256')!=hashlib.sha256(raw).hexdigest():
            raise ValueError('SAM3 model or RGB identity differs')
        if result['found']:
            if self.transport=='inline':
                data=base64.b64decode(result.pop('mask_base64'),validate=True)
                mask=np.load(io.BytesIO(data),allow_pickle=False)
            else:
                if Path(result['mask_path']).resolve()!=output:raise ValueError('SAM3 output path differs')
                with output.open('rb')as stream:mask=np.load(stream,allow_pickle=False)
            if mask.ndim!=2 or mask.dtype!=np.bool_:raise ValueError('Expected a boolean RGB mask')
            if self.transport=='inline':
                output.parent.mkdir(parents=True,exist_ok=True)
                with output.open('xb')as stream:stream.write(data)
                result['mask_path']=str(output)
            result['mask']=mask
        return result
