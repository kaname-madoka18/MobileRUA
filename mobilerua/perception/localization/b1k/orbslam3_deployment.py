"""Recorded native ORB deployment selection; no GPU model service is involved."""
import hashlib
import json
from pathlib import Path


def load_deployment(path):
    from mobilerua.config.b1k.paths import ROOT, repo_path
    manifest = json.loads(repo_path(path).read_text())
    if manifest.get('protocol') != 'orbslam3_rgbd_pipe_v3':
        raise ValueError('Native ORB deployment requires v3 snapshot map/origin identity and pose provenance')
    for key in ('executable','native_binary','vocabulary'):
        if key in manifest:manifest[key]['path']=str(repo_path(manifest[key]['path']))
    for key in ('libraries','wrapper_sources'):
        for item in manifest.get(key,[]):item['path']=str(repo_path(item['path']))
    if manifest.get('validation',{}).get('report'):
        manifest['validation']['report']=str(repo_path(manifest['validation']['report']))
    if manifest.get('validation', {}).get('passed') is not True:
        raise ValueError('Actual native ORB RGB-D replay must pass before a controller run')
    artifacts={key:manifest[key] for key in ('executable','native_binary','vocabulary')}
    artifacts.update({f'library_{index}':item for index,item in enumerate(manifest.get('libraries',[]))})
    for index,item in enumerate(manifest.get('wrapper_sources',[])):
        source = Path(item['path'])
        relative = str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source)
        if relative.startswith(('src/', 'deployment/', 'vendor/')):
            from mobilerua.evaluation.b1k.relocation import verify_relocated_sources
            item['migration_verified_sources'] = verify_relocated_sources({relative:item['sha256']}, root=ROOT)
        else:
            artifacts[f'wrapper_{index}']=item
    for key,item in artifacts.items():
        artifact = Path(item['path'])
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Native ORB deployment artifact changed: ' + key)
    validation=manifest['validation']
    if hashlib.sha256(Path(validation['report']).read_bytes()).hexdigest()!=validation['sha256']:
        raise ValueError('Native ORB actual replay report changed')
    return manifest


def remote_path(item):
    from mobilerua.config.b1k.paths import repo_path, remote_path as resolve_remote
    return resolve_remote(repo_path(item.get('remote_path') or item['path']))
