"""Content-addressed source evidence for experiment manifests."""
from pathlib import Path
import hashlib
import json
from .. import __version__


def _external_asset_roots(root: Path) -> tuple[str, ...]:
    manifest_path = root / 'robots' / 'r1_pro' / 'asset_manifest.json'
    if not manifest_path.is_file():
        return ()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    roots = []
    for entry in manifest.get('resource_roots', ()):
        if isinstance(entry, str):
            rel = entry.removeprefix('mobilerua/').rstrip('/')
            if rel:
                roots.append(rel)
    return tuple(roots)


def _is_external_asset(rel: str, excluded: tuple[str, ...]) -> bool:
    return any(rel == item or rel.startswith(item + '/') for item in excluded)


def source_manifest(root: Path | None = None):
    root = Path(__file__).resolve().parent.parent if root is None else Path(root)
    excluded = _external_asset_roots(root)
    files = {}
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix.lower() not in {'.py', '.yaml', '.yml', '.json', '.toml', '.txt'}:
            continue
        if '__pycache__' in p.parts:
            continue
        rel = str(p.relative_to(root))
        if _is_external_asset(rel, excluded):
            continue
        files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    aggregate = hashlib.sha256(''.join(f'{k}:{v}\n' for k,v in files.items()).encode()).hexdigest()
    return {'package': 'mobilerua', 'version': __version__,
            'source_sha256': aggregate, 'files': files}


def checkout_manifest():
    """Git identity when running from a checkout; never infer it from a parent repo."""
    import subprocess
    root = Path(__file__).resolve().parent.parent.parent
    if not (root / '.git').exists():
        return {'commit': None, 'dirty': None, 'exact_tag': None}
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args],
            stderr=subprocess.DEVNULL, timeout=5, text=True).strip()
    try:
        commit = git('rev-parse', 'HEAD')
        dirty = bool(git('status', '--porcelain', '--untracked-files=normal'))
        try:
            tag = git('describe', '--tags', '--exact-match', 'HEAD')
        except subprocess.SubprocessError:
            tag = None
        return {'commit': commit, 'dirty': dirty, 'exact_tag': tag}
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'dirty': None, 'exact_tag': None}


def sha256_file(path: str | Path) -> str:
    """Hash one non-symlink snapshot file deterministically."""
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"Snapshot file is missing or is a symlink: {target}")
    before = target.stat()
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    after = target.stat()
    if any(getattr(before, k) != getattr(after, k) for k in ("st_dev", "st_ino", "st_size", "st_mtime_ns")):
        raise ValueError(f"Snapshot file changed while hashing: {target}")
    return digest.hexdigest()
