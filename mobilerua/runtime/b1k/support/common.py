import json
from datetime import datetime, timezone
from pathlib import Path

_append_writer=None

def set_append_writer(writer):
    """Install one process-local, ordered telemetry writer for an episode."""
    global _append_writer
    previous,_append_writer=_append_writer,writer
    return previous

def now():
    return datetime.now(timezone.utc).isoformat()

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def append(path, value):
    writer=_append_writer
    if writer is not None:
        try:name=str(Path(path).relative_to(writer.root))
        except ValueError:pass
        else:
            writer.append(name,value)
            return
    with Path(path).open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')
