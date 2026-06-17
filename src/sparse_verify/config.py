"""Small configuration helpers for prototype scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file.

    PyYAML is preferred when available. The fallback parser intentionally covers
    only the small YAML subset used by the current prototype config files.
    """

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except ModuleNotFoundError:
        return _load_simple_yaml(text)


def _load_simple_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any, Any, str | int | None]] = [(-1, root, None, None)]

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if stripped.startswith("- "):
            while stack and indent <= stack[-1][0]:
                stack.pop()
            if not stack:
                raise ValueError("fallback YAML loader found a list item without a parent")

            top_indent, container, parent, parent_key = stack[-1]
            if isinstance(container, dict) and not container:
                if parent is None or parent_key is None:
                    raise ValueError("fallback YAML loader cannot convert root mapping to a list")
                container = []
                if isinstance(parent, dict):
                    parent[parent_key] = container
                elif isinstance(parent, list) and isinstance(parent_key, int):
                    parent[parent_key] = container
                stack[-1] = (top_indent, container, parent, parent_key)

            if not isinstance(container, list):
                raise ValueError("fallback YAML loader found a list item under a mapping value")

            item = stripped[2:].strip()
            if item == "":
                child: dict[str, Any] = {}
                container.append(child)
                stack.append((indent, child, container, len(container) - 1))
            else:
                container.append(_parse_scalar_or_list(item))
            continue

        key, sep, value = stripped.partition(":")
        if not sep:
            continue

        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not isinstance(parent, dict):
            raise ValueError("fallback YAML loader only supports mapping entries under mappings")

        value = value.strip()
        if value == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child, parent, key))
        else:
            parent[key] = _parse_scalar_or_list(value)

    return root


def load_spec_dims(path: str | Path) -> dict[str, int]:
    """Load concrete dimensions from a spec instance.

    This keeps the prototype scripts independent of PyYAML while the schema is
    still moving. The full verifier should replace this with a real schema parser.
    """

    try:
        spec = load_yaml(path)
        domains = spec["domains"]
        return {
            "B": int(domains["batch_size"]),
            "Hq": int(domains["query"]["num_heads"]),
            "Hkv": int(domains["key_value"]["num_heads"]),
            "Q_CAP": int(domains["query"]["capacity"]),
            "KV_CAP": int(domains["key_value"]["capacity"]),
            "D": int(domains["qk_dim"]),
            "Dv": int(domains["value_dim"]),
        }
    except ValueError:
        return _load_spec_dims_by_scan(Path(path))


def load_diagonal_spec_instance(path: str | Path) -> dict[str, int]:
    """Backward-compatible alias for older smoke-test scripts."""

    return load_spec_dims(path)


def _load_spec_dims_by_scan(path: Path) -> dict[str, int]:
    values: dict[str, int] = {}
    section: list[str] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if indent == 0:
            key = stripped.split(":", 1)[0]
            section = [key]
            continue
        if section[:1] != ["domains"]:
            continue

        if indent == 2:
            key, _, value = stripped.partition(":")
            value = value.strip()
            if value:
                if key == "batch_size":
                    values["B"] = int(value)
                elif key == "qk_dim":
                    values["D"] = int(value)
                elif key == "value_dim":
                    values["Dv"] = int(value)
                section = ["domains", key]
            else:
                section = ["domains", key]
            continue

        if indent == 4 and len(section) == 2:
            key, _, value = stripped.partition(":")
            value = int(value.strip())
            parent = section[1]
            if parent == "query":
                if key == "capacity":
                    values["Q_CAP"] = value
                elif key == "num_heads":
                    values["Hq"] = value
            elif parent == "key_value":
                if key == "capacity":
                    values["KV_CAP"] = value
                elif key == "num_heads":
                    values["Hkv"] = value

    required = ["B", "Hq", "Hkv", "Q_CAP", "KV_CAP", "D", "Dv"]
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"missing dimensions in {path}: {missing}")
    return values


def _parse_scalar_or_list(value: str) -> Any:
    if value in {"null", "Null", "NULL", "~"}:
        return None
    if value == "true":
        return True
    if value == "false":
        return False
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    if value.startswith("'") and value.endswith("'"):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar_or_list(part.strip()) for part in inner.split(",")]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value
