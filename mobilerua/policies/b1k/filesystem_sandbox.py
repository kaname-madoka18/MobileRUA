"""A disposable filesystem and PID namespace for a single agent process."""
from __future__ import annotations

import json
import os
import base64
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import tomllib
from urllib.parse import urlsplit,urlunsplit,unquote


def prefer_http_connect(environment, endpoint):
    """Use an existing mixed proxy's HTTP transport only after a successful probe."""
    proxy=environment.get('HTTPS_PROXY') or environment.get('https_proxy') or environment.get('ALL_PROXY')
    if not proxy:return False
    parsed=urlsplit(proxy)
    if parsed.scheme not in ('socks5','socks5h') or not parsed.hostname:return False
    target=urlsplit(endpoint)
    if not target.hostname:return False
    authority=f'{target.hostname}:{target.port or (443 if target.scheme=="https" else 80)}'
    headers=f'CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n'
    if parsed.username is not None:
        credentials=unquote(parsed.username)+':'+unquote(parsed.password or '')
        headers+='Proxy-Authorization: Basic '+base64.b64encode(credentials.encode()).decode()+'\r\n'
    try:
        with socket.create_connection((parsed.hostname,parsed.port or 1080),timeout=2) as stream:
            stream.sendall((headers+'\r\n').encode())
            response=stream.recv(128).split(b'\r\n',1)[0].split()
        if len(response)<2 or not response[0].startswith(b'HTTP/') or response[1]!=b'200':return False
    except (OSError,ValueError):return False
    for name in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
        current=urlsplit(environment.get(name,''))
        if current.scheme in ('socks5','socks5h') and current.netloc==parsed.netloc:
            environment[name]=urlunsplit(current._replace(scheme='http'))
    return True


def _toml(value):
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return '[' + ', '.join(_toml(item) for item in value) + ']'
    if isinstance(value, dict):
        return '{' + ', '.join(_toml(key) + ' = ' + _toml(item) for key, item in value.items()) + '}'
    raise ValueError('Unsupported Codex connection configuration value')


class FilesystemSandbox:
    """Only runtime files and the disposable workspace are mounted, never / or HOME."""

    def __init__(self, executable, *, codex_home=None, compatible_proxy=False, runtime_helpers=()):
        self.executable = Path(executable).resolve(strict=True)
        self.bwrap = shutil.which('bwrap')
        if not self.bwrap:
            raise FileNotFoundError('Filesystem isolation requires bubblewrap (apt install bubblewrap)')
        self._temporary = tempfile.TemporaryDirectory(prefix='mobilerua-codex-')
        self.root = Path(self._temporary.name)
        self.workspace = self.root / 'workspace'
        self.home = self.root / 'codex'
        self.workspace.mkdir(mode=0o700)
        self.home.mkdir(mode=0o700)
        try:
            source = Path(codex_home or os.environ.get('CODEX_HOME', Path.home() / '.codex'))
            original = source / 'config.toml'
            config = tomllib.loads(original.read_text()) if original.is_file() else {}
            # Keep connection settings, never user projects, global skills, agents or MCPs.
            connection = {key: config[key] for key in ('model_provider', 'chatgpt_base_url',
                'disable_response_storage', 'service_tier', 'cli_auth_credentials_store',
                'forced_chatgpt_workspace_id') if key in config}
            provider = config.get('model_provider', 'openai').lower()
            providers = {key: value for key, value in config.get('model_providers', {}).items()
                if key.lower() == provider}
            if providers:
                connection['model_providers'] = providers
            connection['cli_auth_credentials_store'] = 'file'
            (self.home / 'config.toml').write_text(''.join(
                _toml(key) + ' = ' + _toml(value) + '\n' for key, value in connection.items()))
            auth = source / 'auth.json'
            if auth.is_file():
                shutil.copyfile(auth, self.home / 'auth.json')
                (self.home / 'auth.json').chmod(0o600)
            allowed = {'LANG', 'LC_ALL', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY',
                'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy', 'OPENAI_API_KEY', 'CODEX_API_KEY'}
            allowed.update(('OPENAI_BASE_URL','CHATGPT_BASE_URL','OPENAI_ORG_ID','OPENAI_PROJECT_ID'))
            allowed.update(value['env_key'] for value in providers.values() if value.get('env_key'))
            self.environment = {key: os.environ[key] for key in allowed if key in os.environ}
            self.environment.update(PATH='/usr/bin:/bin', HOME='/home/codex', CODEX_HOME='/codex',
                TMPDIR='/tmp', SSL_CERT_FILE='/etc/ssl/certs/ca-certificates.crt',SSL_CERT_DIR='/etc/ssl/certs')
            endpoint=connection.get('chatgpt_base_url') or next((p['base_url'] for p in providers.values()
                if p.get('base_url')),'https://api.openai.com')
            self.http_connect_proxy=compatible_proxy and prefer_http_connect(self.environment,endpoint)
            self.runtime_helpers = {}
            for name in runtime_helpers:
                helper = self.executable.with_name(name).resolve(strict=True)
                self.runtime_helpers[name] = helper
            libraries = set()
            for executable in (self.executable, *self.runtime_helpers.values()):
                with executable.open('rb') as stream:
                    if stream.read(4) != b'\x7fELF':
                        raise ValueError('Filesystem sandbox requires native executable runtime files')
                linked = subprocess.run(['ldd', str(executable)], capture_output=True,
                    text=True, timeout=10)
                libraries.update(Path(name) for name in re.findall(r'/[^\s()]+', linked.stdout)
                    if Path(name).is_file())
            self.libraries = sorted(libraries)
        except BaseException:
            self.close()
            raise

    def model_path(self, host_path):
        return str(Path('/workspace') / Path(host_path).resolve().relative_to(self.workspace.resolve()))

    def command(self, *arguments):
        command = [self.bwrap, '--unshare-user', '--unshare-pid', '--unshare-ipc', '--unshare-uts',
            '--die-with-parent', '--new-session', '--cap-drop', 'ALL', '--dev', '/dev',
            # Nested containers can forbid mounting procfs. Expose only the
            # executable link needed by current_exe(), never the host's /proc.
            '--dir', '/proc/self', '--symlink', '/usr/bin/agent', '/proc/self/exe',
            '--tmpfs', '/tmp', '--dir', '/home/codex', '--dir', '/etc',
            '--ro-bind', str(self.executable), '/usr/bin/agent',
            '--bind', str(self.workspace), '/workspace', '--bind', str(self.home), '/codex',
            '--chdir', '/workspace']
        for path in self.libraries:
            command += ['--ro-bind', str(path), str(path)]
        for name,path in self.runtime_helpers.items():
            command += ['--ro-bind', str(path), '/usr/bin/'+name]
        for name in ('resolv.conf', 'hosts', 'nsswitch.conf'):
            path = Path('/etc') / name
            if path.is_file():
                command += ['--ro-bind', str(path), str(path)]
        certificates = Path('/etc/ssl/certs')
        if certificates.is_dir():
            command += ['--ro-bind', str(certificates), str(certificates)]
        # Hash-named system CA files commonly link into these public stores.
        for name in ('/usr/share/ca-certificates','/usr/local/share/ca-certificates'):
            if Path(name).is_dir():command+=['--ro-bind',name,name]
        for name in ('/usr/lib/ssl/cert.pem','/etc/ssl/cert.pem'):
            if Path(name).is_file():command+=['--ro-bind',str(Path(name).resolve()),name]
        return [*command, '--', '/usr/bin/agent', *arguments]

    def clear_inputs(self):
        shutil.rmtree(self.workspace / 'input', ignore_errors=True)

    def close(self):
        self._temporary.cleanup()
