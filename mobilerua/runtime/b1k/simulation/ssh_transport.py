"""SSH transport using the caller's authorized key/agent and known_hosts."""
import os


class SSH:
    def __init__(self, host):
        user = os.environ.get("SIM_SSH_USER")
        self.host = user + "@" + host.rsplit("@", 1)[-1] if user else host
        self.environment = os.environ.copy()

    def command(self, host, command):
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=3"]
        identity = self.environment.get("SIM_SSH_IDENTITY")
        if identity:
            argv += ["-i", identity, "-o", "IdentitiesOnly=yes"]
        return argv + [self.host if host == self.host else host, command]

    def close(self):
        pass
