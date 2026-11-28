"""Explicit BDDL-to-navigation goal projection, using only the BDDL definition."""
import re
from pathlib import Path


def parse_bddl(text):
    tokens = iter(re.findall(r"\(|\)|[^\s()]+", re.sub(r";[^\n]*", "", text)))

    def read(token):
        if token != "(":
            return token
        result = []
        for value in tokens:
            if value == ")":
                return result
            result.append(read(value))
        raise ValueError("Unclosed BDDL expression")

    return read(next(tokens))


def sections(path):
    tree = parse_bddl(Path(path).read_text())
    return {part[0]: part[1:] for part in tree if isinstance(part, list) and part}
