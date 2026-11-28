"""固定内容摘要的外置 R1 Pro 资产缓存及工作区绑定。"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile

from mobilerua.config.b1k.paths import ROOT

MANIFEST = 'mobilerua/robots/r1_pro/asset_manifest.json'
PREFIX = 'mobilerua/robots/r1_pro/'
MARKER = 'robot-assets-manifest.json'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _safe(value):
    path = PurePosixPath(value)
    if (not value.startswith(PREFIX) or path.is_absolute() or '..' in path.parts
            or str(path) != value or '\\' in value):
        raise ValueError('Robot asset path escapes its declared package subtree')
    return value


def manifest(checkout=ROOT):
    value = json.loads((Path(checkout) / MANIFEST).read_text())
    if value.get('schema_version') != 1:
        raise ValueError('Unsupported robot asset manifest')
    roots = [_safe(p) for p in value['resource_roots']]
    if len(set(roots)) != len(roots) or any(
            a != b and a.startswith(b + '/') for a in roots for b in roots):
        raise ValueError('Robot asset roots overlap')
    seen = set()
    for row in value['files']:
        path = _safe(row['path'])
        if (path in seen or not any(path == p or path.startswith(p + '/') for p in roots)
                or type(row['size']) is not int or row['size'] < 0
                or len(row['sha256']) != 64
                or any(c not in '0123456789abcdef' for c in row['sha256'])):
            raise ValueError('Invalid or duplicate robot asset identity')
        seen.add(path)
    identity = {key: value[key] for key in ('resource_roots', 'files')}
    actual = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False).encode()).hexdigest()
    if not seen or actual != value['bundle_sha256']:
        raise ValueError('Robot asset bundle identity changed')
    return value


def verify(cache, *, checkout=ROOT):
    """逐文件验证本地独立副本；不从种子目录隐式补齐。"""
    cache = Path(cache).resolve(strict=True)
    expected = manifest(checkout)
    if json.loads((cache / MARKER).read_text()) != expected:
        raise ValueError('Robot asset cache belongs to another manifest')
    for row in expected['files']:
        path = cache / row['path']
        if (path.is_symlink() or not path.resolve().is_relative_to(cache)
                or not path.is_file() or path.stat().st_size != row['size']
                or digest(path) != row['sha256']):
            raise ValueError('Missing or changed robot asset: ' + row['path'])
    return dict(root=str(cache), bundle_sha256=expected['bundle_sha256'],
        files=len(expected['files']), bytes=sum(p['size'] for p in expected['files']))


def populate(source, cache_directory, *, checkout=ROOT):
    """校验只读种子后复制并原子发布；缓存不依赖原 checkout。"""
    expected = manifest(checkout)
    parent = Path(cache_directory).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / expected['bundle_sha256']
    lock_path = parent / (expected['bundle_sha256'] + '.lock')
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            verify(destination, checkout=checkout)
            return destination
        source = Path(source).resolve(strict=True)
        staging = Path(tempfile.mkdtemp(prefix='.robot-assets-', dir=parent))
        try:
            for row in expected['files']:
                original, target = source / row['path'], staging / row['path']
                if not original.is_file() and row.get('source') and '..' not in Path(row['source']).parts:
                    alt = source / row['source']
                    if alt.is_file():
                        original = alt
                if (not original.is_file() or original.stat().st_size != row['size']
                        or digest(original) != row['sha256']):
                    raise ValueError('Robot asset seed differs: ' + row['path'])
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
                target.chmod(0o444)
            (staging / MARKER).write_text(json.dumps(expected, ensure_ascii=False, indent=2) + '\n')
            verify(staging, checkout=checkout)
            os.rename(staging, destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return destination


def bind(cache, *, checkout=ROOT, create=False):
    """只绑定清单声明的位置；拒绝替换已有目录或错误链接。"""
    checkout = Path(checkout).resolve(strict=True)
    cache = Path(cache).resolve(strict=True)
    if checkout.is_relative_to(cache):
        raise ValueError('Checkout cannot be inside the robot asset cache')
    result = verify(cache, checkout=checkout)
    expected = manifest(checkout)
    roots = expected['resource_roots']
    identities = {row['path']: row for row in expected['files']}
    # Validate all existing bindings before publishing any new ones.
    missing, copies, linked = [], [], []
    for name in roots:
        path, target = checkout / name, cache / name
        if not path.parent.resolve().is_relative_to(checkout):
            raise ValueError('Robot asset binding parent escapes checkout: ' + name)
        if path.is_symlink():
            if Path(os.readlink(path)).is_absolute() or path.resolve(strict=True) != target:
                raise ValueError('Robot asset binding points elsewhere: ' + name)
            if target.is_file():
                copies.append((path, target))
        elif path.exists():
            if (not target.is_file() or not path.is_file()
                    or path.stat().st_size != identities[name]['size']
                    or digest(path) != identities[name]['sha256']):
                raise ValueError('Refusing to replace existing robot asset directory: ' + name)
        else:
            (copies if target.is_file() else missing).append((path, target))
        if target.is_dir():
            linked.append(name)
    if (missing or copies) and not create:
        raise FileNotFoundError('Run robot asset bind or prepare before doctor')
    for path, target in missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(os.path.relpath(target, path.parent), target_is_directory=target.is_dir())
    for path, target in copies:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix='.robot-asset-', dir=path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, 'wb') as destination, target.open('rb') as source:
                shutil.copyfileobj(source, destination)
            identity = identities[path.relative_to(checkout).as_posix()]
            if digest(temporary) != identity['sha256']:
                raise ValueError('Robot asset changed during binding')
            temporary.chmod(0o444)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return dict(result, relative_bindings=linked,
        copied_files=[p for p in roots if p not in linked])


def configured_cache(config, *, checkout=ROOT):
    value = config['assets'].get('robot_source') or os.environ.get('B1K_ROBOT_ASSET_ROOT')
    if value is None:
        return Path(checkout) / 'data/b1k-robot-assets' / manifest(checkout)['bundle_sha256']
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if '$' in expanded:
        raise ValueError('Unresolved robot asset cache path')
    path = Path(expanded)
    return path if path.is_absolute() else Path(checkout) / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('populate', 'verify', 'bind'))
    parser.add_argument('--checkout', type=Path, default=ROOT)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--cache-directory', type=Path)
    parser.add_argument('--root', type=Path)
    args = parser.parse_args()
    if args.command == 'populate':
        if args.source_root is None or args.cache_directory is None:
            parser.error('populate requires --source-root and --cache-directory')
        cache = populate(args.source_root, args.cache_directory, checkout=args.checkout)
        result = verify(cache, checkout=args.checkout)
    else:
        if args.root is None:
            parser.error('--root is required')
        result = (bind(args.root, checkout=args.checkout, create=True)
            if args.command == 'bind' else verify(args.root, checkout=args.checkout))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
