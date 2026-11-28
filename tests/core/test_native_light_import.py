"""原生执行子进程无需加载协调端配置校验器即可导入包。"""
import os
from pathlib import Path
import subprocess
import sys


def test_native_package_import_does_not_require_pydantic(tmp_path):
    root=Path(__file__).resolve().parents[2]
    code='''
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='pydantic' or fullname.startswith('pydantic.'):
            raise ImportError('coordinator dependency blocked in native worker')
sys.meta_path.insert(0,Block())
import mobilerua
from mobilerua.config.b1k.paths import ROOT
assert 'pydantic' not in sys.modules
assert 'b1k' in mobilerua.list_environments()
'''
    subprocess.run([sys.executable,'-c',code],cwd=tmp_path,
                   env=dict(os.environ,PYTHONPATH=str(root)),check=True,timeout=20)
