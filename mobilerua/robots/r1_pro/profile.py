"""Install the pinned robot into a private, immutable dataset overlay."""
import errno
import gzip
import json
import os
from pathlib import Path
import shutil
import tempfile

from mobilerua.config.b1k.paths import ROOT

UPSTREAM_REVISION = '69b811646beaf6409194fc505ee70fb45e12da44'
SIMULATOR_REVISION = '26f2c7ef7b9cf96bd0414f81e1e751e493762779'
PROFILE_ROOT = ROOT / 'mobilerua/robots/r1_pro/assets/profile'
ROBOT_CONFIG = PROFILE_ROOT / 'evaluator_robot.yaml'
ROBOT_URDF = PROFILE_ROOT / 'assets/models/r1pro/urdf/r1pro_8dof_hf250.urdf'


def dataset_overlay(source, destination):
    """Publish a versioned overlay without changing shared simulation assets."""
    source = Path(source).resolve(strict=True)
    existing=source/'roboharness_profile.json'
    if existing.is_file() and json.loads(existing.read_text()).get('revision')==UPSTREAM_REVISION:
        return source
    destination = Path(destination) / UPSTREAM_REVISION
    marker = destination / 'roboharness_profile.json'
    if marker.is_file():
        record = json.loads(marker.read_text())
        if record != dict(revision=UPSTREAM_REVISION, source=str(source)):
            raise ValueError('Robot overlay belongs to a different source dataset')
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.robot-overlay-', dir=destination.parent))
    try:
        assets_name = 'omnigibson-robot-assets'
        for item in source.iterdir():
            if item.name != assets_name:
                (staging / item.name).symlink_to(item, target_is_directory=item.is_dir())
        assets = staging / assets_name
        assets.mkdir()
        for item in (source / assets_name).iterdir():
            if item.name != 'models':
                (assets / item.name).symlink_to(item, target_is_directory=item.is_dir())
        models = assets / 'models'
        models.mkdir()
        for item in (source / assets_name / 'models').iterdir():
            if item.name != 'r1pro':
                (models / item.name).symlink_to(item, target_is_directory=item.is_dir())
        shutil.copytree(PROFILE_ROOT / 'assets/models/r1pro', models / 'r1pro')
        for archive in (models / 'r1pro').rglob('*.gz'):
            with gzip.open(archive, 'rb') as src, archive.with_suffix('').open('wb') as dst:
                shutil.copyfileobj(src, dst)
        (staging / marker.name).write_text(json.dumps(dict(
            revision=UPSTREAM_REVISION, source=str(source)), indent=2) + '\n')
        try:
            os.rename(staging, destination)
        except OSError as error:
            if error.errno not in (errno.EEXIST,errno.ENOTEMPTY):raise
            return dataset_overlay(source, destination.parent)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def evaluator_robot_config():
    import yaml
    return yaml.safe_load(ROBOT_CONFIG.read_text())
