"""外置资源必须独立、完整且不能覆盖已有工作区。"""
import hashlib
import json
import os
from pathlib import Path
import shutil

import pytest

from mobilerua.robots.r1_pro import asset_cache as assets


@pytest.fixture
def resource(tmp_path):
    checkout = tmp_path / 'checkout'
    prefix = assets.PREFIX + 'assets/profile/assets'
    image = assets.PREFIX + 'assets/robot_config/three_views.png'
    contents = {prefix + '/model.urdf': b'public robot geometry',
                prefix + '/meshes/model.obj': b'vertex and faces', image: b'PNG reference'}
    rows = [dict(path=p, size=len(b), sha256=hashlib.sha256(b).hexdigest())
            for p, b in sorted(contents.items())]
    identity = dict(resource_roots=[prefix, image], files=rows)
    manifest = dict(schema_version=1, bundle_sha256=hashlib.sha256(json.dumps(identity,
        sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest(), **identity)
    path = checkout / assets.MANIFEST
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest))
    seed = tmp_path / 'seed'
    for path, data in contents.items():
        target = seed / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return checkout, seed, tmp_path / 'cache', manifest


def test_cache_survives_seed_removal_and_binds_relative_paths(resource):
    checkout, seed, parent, manifest = resource
    cache = assets.populate(seed, parent, checkout=checkout)
    shutil.rmtree(seed)
    assert assets.populate(seed, parent, checkout=checkout) == cache
    assert assets.verify(cache, checkout=checkout)['files'] == 3
    assets.bind(cache, checkout=checkout, create=True)
    link = checkout / manifest['resource_roots'][0]
    assert link.is_symlink() and not Path(os.readlink(link)).is_absolute()
    assert (link / 'model.urdf').read_bytes() == b'public robot geometry'
    image = checkout / manifest['resource_roots'][1]
    assert image.read_bytes() == b'PNG reference' and not image.is_symlink()
    assert assets.bind(cache, checkout=checkout)['bundle_sha256'] == manifest['bundle_sha256']


def test_bad_seed_does_not_publish_partial_cache(resource):
    checkout, seed, parent, manifest = resource
    path = seed / manifest['files'][0]['path']
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='seed differs'):
        assets.populate(seed, parent, checkout=checkout)
    assert not (parent / manifest['bundle_sha256']).exists()
    assert not list(parent.glob('.robot-assets-*'))


def test_corrupt_cache_is_rejected_before_binding(resource):
    checkout, seed, parent, manifest = resource
    cache = assets.populate(seed, parent, checkout=checkout)
    path = cache / manifest['files'][0]['path']
    path.chmod(0o644)
    path.write_bytes(b'x' * path.stat().st_size)
    with pytest.raises(ValueError, match='changed robot asset'):
        assets.bind(cache, checkout=checkout, create=True)
    assert not (checkout / manifest['resource_roots'][0]).exists()


def test_existing_asset_directory_is_preserved(resource):
    checkout, seed, parent, manifest = resource
    cache = assets.populate(seed, parent, checkout=checkout)
    destination = checkout / manifest['resource_roots'][0]
    destination.mkdir(parents=True)
    (destination / 'owned.txt').write_text('keep')
    with pytest.raises(ValueError, match='Refusing to replace'):
        assets.bind(cache, checkout=checkout, create=True)
    assert (destination / 'owned.txt').read_text() == 'keep'


def test_missing_and_wrong_bindings_are_not_silently_replaced(resource):
    checkout, seed, parent, manifest = resource
    cache = assets.populate(seed, parent, checkout=checkout)
    with pytest.raises(FileNotFoundError, match='bind or prepare'):
        assets.bind(cache, checkout=checkout)
    target = checkout / manifest['resource_roots'][0]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(seed / manifest['resource_roots'][0])
    with pytest.raises(ValueError, match='points elsewhere'):
        assets.bind(cache, checkout=checkout, create=True)
    assert target.is_symlink()


def test_manifest_path_traversal_is_rejected(resource):
    checkout, _, _, manifest = resource
    manifest['resource_roots'] = [assets.PREFIX + '../../code']
    (checkout / assets.MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='escapes'):
        assets.manifest(checkout)


def test_validation_source_keys_stay_canonical_across_frozen_checkout(tmp_path, resource, monkeypatch):
    from mobilerua.evaluation.b1k.validation_sources import validated_sources, validation_source_sha256

    monkeypatch.delenv('B1K_DEPENDENCY_SOURCES', raising=False)
    checkout, seed, _, manifest = resource
    cache = assets.populate(seed, checkout / 'outputs/robot-assets', checkout=checkout)
    assets.bind(cache, checkout=checkout, create=True)
    for rel, text in (('probe.py', 'PROBE = 1\n'), ('mobilerua/placeholder.py', 'X = 1\n')):
        target = checkout / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    asset_rel = manifest['resource_roots'][0] + '/model.urdf'
    image_rel = manifest['resource_roots'][1]
    hashes = validation_source_sha256(
        checkout / 'probe.py',
        root=checkout,
        extra=[checkout / asset_rel, checkout / image_rel],
    )
    assert not any(key.startswith('outputs/') for key in hashes)
    assert hashes[asset_rel]
    assert hashes[image_rel]

    frozen = tmp_path / 'frozen'
    (frozen / assets.MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (frozen / assets.MANIFEST).write_text((checkout / assets.MANIFEST).read_text())
    assets.bind(cache, checkout=frozen, create=True)
    for rel, text in (('probe.py', 'PROBE = 1\n'), ('mobilerua/placeholder.py', 'X = 1\n')):
        target = frozen / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    frozen_hashes = validation_source_sha256(
        frozen / 'probe.py',
        root=frozen,
        extra=[frozen / asset_rel, frozen / image_rel],
    )
    assert frozen_hashes == hashes
    assert validated_sources({'source_sha256': hashes}, root=frozen) == hashes


def test_source_manifest_invariant_across_asset_binding(tmp_path):
    from mobilerua.core.provenance import source_manifest

    checkout = tmp_path / 'checkout'
    pkg = checkout / 'mobilerua'
    asset_json = assets.PREFIX + 'assets/task_data.json'
    asset_dir = assets.PREFIX + 'assets/profile/assets'
    contents = {asset_json: b'{"tasks": []}', asset_dir + '/extra.json': b'{"x": 1}'}
    rows = [dict(path=p, size=len(b), sha256=hashlib.sha256(b).hexdigest())
            for p, b in sorted(contents.items())]
    identity = dict(resource_roots=[asset_dir, asset_json], files=rows)
    manifest = dict(schema_version=1, bundle_sha256=hashlib.sha256(json.dumps(identity,
        sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest(), **identity)
    (checkout / assets.MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (checkout / assets.MANIFEST).write_text(json.dumps(manifest))
    (pkg / '__init__.py').write_text('__version__ = "0.1.0"\n')

    seed = tmp_path / 'seed'
    for rel, data in contents.items():
        dst = seed / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)

    before = source_manifest(pkg)
    cache = assets.populate(seed, checkout / 'outputs/robot-assets', checkout=checkout)
    assets.bind(cache, checkout=checkout, create=True)
    after = source_manifest(pkg)

    assert before['source_sha256'] == after['source_sha256']
    assert 'robots/r1_pro/assets/task_data.json' not in after['files']
    assert 'robots/r1_pro/asset_manifest.json' in after['files']

    real = source_manifest()
    assert 'robots/r1_pro/assets/task_data.json' not in real['files']
    assert 'robots/r1_pro/assets/tool_catalog.json' not in real['files']
    assert 'robots/r1_pro/asset_manifest.json' in real['files']


def test_worker_freeze_binds_external_robot_assets(tmp_path, resource):
    from mobilerua.sim.b1k.worker import _bind_frozen_robot_assets

    checkout, seed, _, manifest = resource
    cache = assets.populate(seed, checkout / 'outputs/robot-assets', checkout=checkout)
    assets.bind(cache, checkout=checkout, create=True)

    frozen = tmp_path / 'episode_001/source'
    (frozen / assets.MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (frozen / assets.MANIFEST).write_text((checkout / assets.MANIFEST).read_text())
    copied = manifest['resource_roots'][1]
    (frozen / copied).parent.mkdir(parents=True, exist_ok=True)
    (frozen / copied).write_bytes((checkout / copied).read_bytes())

    bound = _bind_frozen_robot_assets(frozen, source_root=checkout)
    assert bound is not None
    assert bound['bundle_sha256'] == manifest['bundle_sha256']
    link = frozen / manifest['resource_roots'][0]
    assert link.is_symlink() and not Path(os.readlink(link)).is_absolute()
    assert (link / 'model.urdf').read_bytes() == b'public robot geometry'
