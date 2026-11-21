"""Validation for the JSON Schema subset used to constrain model replies."""

import json
from typing import Any, cast

from reader_testing.replies import Body, Reply


def mismatch(value: Any, schema: Body, where: str = "$") -> str | None:
    """Where value departs from schema, in the subset of JSON Schema the scripts write: type, properties, required,
    additionalProperties false, items and anyOf. None when it conforms."""
    if "anyOf" in schema:
        options = [mismatch(value, option, where) for option in schema["anyOf"]]
        return (
            None
            if None in options
            else f"{where} 不符合 anyOf 的任何一项（{'；'.join(o for o in options if o)}）"
        )
    kinds = schema.get("type", [])
    if isinstance(kinds, str):
        kinds = [kinds]
    if kinds and not any(_is(value, kind) for kind in kinds):
        return f"{where} 应为 {' 或 '.join(kinds)}"
    match value:
        case dict():
            fields = cast(dict[str, Any], value)
            properties: dict[str, Body] = schema.get("properties", {})
            if missing := [
                name for name in schema.get("required", []) if name not in fields
            ]:
                return f"{where} 缺少字段 {'、'.join(missing)}"
            if schema.get("additionalProperties") is False and (
                extra := [name for name in fields if name not in properties]
            ):
                return f"{where} 多出字段 {'、'.join(extra)}"
            return next(
                (
                    m
                    for name, item in fields.items()
                    if name in properties
                    and (m := mismatch(item, properties[name], f"{where}.{name}"))
                ),
                None,
            )
        case list() if "items" in schema:
            return next(
                (
                    m
                    for i, item in enumerate(cast(list[Any], value))
                    if (m := mismatch(item, schema["items"], f"{where}[{i}]"))
                ),
                None,
            )
        case _:
            return None


def _is(value: Any, kind: str) -> bool:
    match kind:
        case "object":
            return isinstance(value, dict)
        case "array":
            return isinstance(value, list)
        case "string":
            return isinstance(value, str)
        case "boolean":
            return isinstance(value, bool)
        case "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        case "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        case "null":
            return value is None
        case _:
            raise ValueError(f"不支持的 schema 类型：{kind!r}")


def conforming(reply: Reply, schema: Body) -> None:
    """Raises when an answer asked for in a schema is not JSON or departs from the schema; an endpoint that enforces the
    schema does not give such an answer, so the error names the cause and is not sent again.
    """
    try:
        problem = mismatch(json.loads(reply.text), schema)
        failure = f"回答不符合请求中的 JSON schema：{problem}" if problem else ""
    except json.JSONDecodeError as e:
        failure = f"回答不是合法的 JSON（第 {e.pos} 个字符处：{e.msg}）"
    if failure:
        raise RuntimeError(
            f"{failure}。接口可能未执行 schema；回答开头：{reply.text[:200]!r}"
        )
