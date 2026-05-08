from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from tree_sitter import Language, Node, Parser
from tree_sitter_typescript import language_typescript

try:
    from tree_sitter_typescript import language_tsx
except ImportError:  # pragma: no cover
    language_tsx = None

JSX_NODE_TYPES = {
    "jsx_element",
    "jsx_self_closing_element",
    "jsx_fragment",
}

DECORATOR_ANGULAR = {
    "Component",
    "Directive",
    "Pipe",
    "NgModule",
    "Injectable",
    "Input",
    "Output",
    "ViewChild",
    "ContentChild",
}

DECORATOR_NEST = {
    "Controller",
    "Module",
    "Injectable",
    "Get",
    "Post",
    "Put",
    "Patch",
    "Delete",
    "Body",
    "Param",
    "Query",
    "Req",
    "Res",
    "MessagePattern",
    "SubscribeMessage",
}

CLASSISH_TYPES = {
    "Class",
    "Service",
    "Component",
    "Directive",
    "Pipe",
    "Controller",
    "Module",
    "Interface",
    "TypeAlias",
    "Enum",
}

BODY_CHILD_TYPES = {
    "class_declaration": {"class_body"},
    "function_declaration": {"statement_block"},
    "method_definition": {"statement_block"},
    "arrow_function": {"statement_block"},
    "interface_declaration": set(),
    "type_alias_declaration": set(),
    "enum_declaration": set(),
}

NAME_CHILD_TYPES = {
    "class_declaration": {"type_identifier", "identifier"},
    "function_declaration": {"identifier"},
    "method_definition": {
        "property_identifier",
        "identifier",
        "private_property_identifier",
    },
    "interface_declaration": {"type_identifier", "identifier"},
    "type_alias_declaration": {"type_identifier", "identifier"},
    "enum_declaration": {"identifier", "type_identifier"},
    "variable_declarator": {"identifier"},
    "public_field_definition": {
        "property_identifier",
        "identifier",
        "private_property_identifier",
    },
    "field_definition": {
        "property_identifier",
        "identifier",
        "private_property_identifier",
    },
    "property_declaration": {
        "property_identifier",
        "identifier",
        "private_property_identifier",
    },
    "property_signature": {
        "property_identifier",
        "identifier",
        "private_property_identifier",
    },
}

FIELD_NODE_TYPES = {
    "property_declaration",
    "public_field_definition",
    "field_definition",
    "property_signature",
}

_JSX_CACHE: dict[tuple[int, int, int], bool] = {}


def normalize_lang(lang: str) -> str:
    mapping = {
        "ts": "typescript",
        "typescript": "typescript",
        "tsx": "tsx",
        "jsx": "tsx",
    }
    return mapping.get(lang.lower(), "typescript")


@lru_cache(maxsize=2)
def get_parser(lang: str) -> Parser:
    kind = normalize_lang(lang)
    grammar = (
        language_tsx()
        if kind == "tsx" and language_tsx is not None
        else language_typescript()
    )
    return Parser(Language(grammar))


def get_text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="ignore")


def compact_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)

    return out


def collect_file_imports(root: Node, source: bytes) -> list[dict[str, Any]]:
    imports: list[dict[str, Any]] = []

    for child in root.children:
        if child.type != "import_statement":
            continue

        raw = get_text(child, source)

        source_match = re.search(r"from\s+['\"](.+?)['\"]", raw)
        imported_source = source_match.group(1) if source_match else ""

        symbols_match = re.search(r"import\s+(type\s+)?\{([^}]+)\}", raw)

        symbols: list[str] = []
        if symbols_match:
            symbols = [compact_ws(x) for x in symbols_match.group(2).split(",")]

        imports.append(
            {
                "source": imported_source,
                "symbols": symbols,
                "type_only": bool(symbols_match and symbols_match.group(1)),
            }
        )

    return imports


def collect_names(node: Node, source: bytes, types: set[str]) -> str:
    for child in node.children:
        if child.type in types:
            return get_text(child, source).strip()
    return ""


def _decorator_name(raw: str) -> str:
    match = re.search(r"@([\w$]+)", raw)
    return match.group(1) if match else raw


def collect_all_decorators(node: Node, source: bytes) -> list[str]:
    decorators: list[str] = []

    # Direct decorator children on the current node.
    for child in node.children:
        if child.type == "decorator":
            decorators.append(_decorator_name(compact_ws(get_text(child, source))))

    # Leading decorators in the current sibling chain.
    sibling = node.prev_named_sibling
    while sibling is not None:
        if sibling.type == "decorator":
            decorators.append(_decorator_name(compact_ws(get_text(sibling, source))))
            sibling = sibling.prev_named_sibling
            continue

        if sibling.type == "export_statement":
            sibling = sibling.prev_named_sibling
            continue

        break

    # Leading decorators reachable through ancestors wrapped by export_statement.
    ancestor = node.parent
    while ancestor is not None:
        prev = ancestor.prev_named_sibling
        while prev is not None:
            if prev.type == "decorator":
                decorators.append(_decorator_name(compact_ws(get_text(prev, source))))
                prev = prev.prev_named_sibling
                continue

            if prev.type == "export_statement":
                prev = prev.prev_named_sibling
                continue

            break

        ancestor = ancestor.parent

    return dedupe(decorators)


def collect_parameter_decorators(node: Node, source: bytes) -> list[str]:
    decorators: list[str] = []

    for child in node.children:
        if child.type != "formal_parameters":
            continue

        stack = [child]
        while stack:
            current = stack.pop()

            if current.type == "decorator":
                decorators.append(
                    _decorator_name(compact_ws(get_text(current, source)))
                )

            stack.extend(current.children)

    return dedupe(decorators)


def collect_modifiers(node: Node, source: bytes) -> list[str]:
    modifiers: list[str] = []

    VALID = {
        "async",
        "public",
        "private",
        "protected",
        "readonly",
        "static",
        "abstract",
    }

    for child in node.children:
        raw = compact_ws(get_text(child, source))

        if raw == "*":
            modifiers.append("generator")
            continue

        if raw in VALID or child.type in VALID:
            modifiers.append(raw)

    return dedupe(modifiers)


def leading_comment_block(source: bytes, start_line: int) -> str:
    lines = source.decode("utf-8", errors="ignore").splitlines()
    idx = start_line - 2
    if idx < 0:
        return ""

    collected: list[str] = []

    while idx >= 0:
        line = lines[idx].rstrip()
        stripped = line.strip()

        if not stripped:
            break

        if stripped.startswith("//"):
            collected.append(stripped[2:].strip())
            idx -= 1
            continue

        if stripped.endswith("*/"):
            block: list[str] = []
            while idx >= 0:
                current = lines[idx].rstrip()
                block.append(current)
                if "/*" in current:
                    break
                idx -= 1

            block.reverse()

            cleaned: list[str] = []
            for item in block:
                s = item.strip()
                s = s.removeprefix("/**").removeprefix("/*").removesuffix("*/").strip()
                if s.startswith("*"):
                    s = s[1:].strip()
                if s:
                    cleaned.append(s)

            return "\n".join(cleaned)

        break

    if not collected:
        return ""

    collected.reverse()
    return "\n".join(collected).strip()


def get_body_start(node: Node) -> int | None:
    body_types = BODY_CHILD_TYPES.get(node.type, set())
    for child in node.children:
        if child.type in body_types:
            return child.start_byte
    return None


def get_signature(node: Node, source: bytes) -> str:
    if node.type == "arrow_function":
        return ""

    first_non_decorator = None
    for child in node.children:
        if child.type != "decorator":
            first_non_decorator = child
            break

    if first_non_decorator is None:
        return compact_ws(get_text(node, source))

    body_start = get_body_start(node)
    end_byte = body_start if body_start is not None else node.end_byte

    return compact_ws(
        source[first_non_decorator.start_byte : end_byte].decode(
            "utf-8", errors="ignore"
        )
    )


def get_arrow_signature(outer_node: Node, arrow_node: Node, source: bytes) -> str:
    named_children = [child for child in arrow_node.children if child.is_named]
    body_start = (
        named_children[-1].start_byte if named_children else arrow_node.end_byte
    )

    if body_start <= outer_node.start_byte:
        body_start = outer_node.end_byte

    return compact_ws(
        source[outer_node.start_byte : body_start].decode("utf-8", errors="ignore")
    )


def has_jsx_descendant(node: Node, source: bytes) -> bool:
    key = (id(source), node.start_byte, node.end_byte)
    cached = _JSX_CACHE.get(key)
    if cached is not None:
        return cached

    stack = [node]
    result = False

    while stack:
        current = stack.pop()

        if current.type in JSX_NODE_TYPES or current.type.startswith("jsx_"):
            result = True
            break

        stack.extend(current.children)

    _JSX_CACHE[key] = result
    return result


def infer_framework(
    code_type: str,
    decorators: list[str],
    has_jsx: bool,
    imports: list[dict[str, Any]] | None = None,
) -> str:
    import_blob = " ".join(
        item.get("source", "") for item in (imports or []) if isinstance(item, dict)
    )

    if "@angular/" in import_blob:
        return "angular"

    if "@nestjs/" in import_blob:
        return "nestjs"

    dec = set(decorators)

    if dec & {
        "Component",
        "Directive",
        "Pipe",
        "NgModule",
    }:
        return "angular"

    if dec & {
        "Controller",
        "Module",
        "Get",
        "Post",
        "Put",
        "Patch",
        "Delete",
        "MessagePattern",
    }:
        return "nestjs"

    if has_jsx or code_type in {"Component", "Hook"}:
        return "react"

    return "typescript"


def classify_class(name: str, decorators: list[str], has_jsx: bool) -> str:
    dec = set(decorators)

    if "Injectable" in dec:
        return "Service"
    if "Component" in dec:
        return "Component"
    if "Directive" in dec:
        return "Directive"
    if "Pipe" in dec:
        return "Pipe"
    if "Controller" in dec:
        return "Controller"
    if "Module" in dec:
        return "Module"
    if has_jsx and name[:1].isupper():
        return "Component"

    return "Class"


def classify_function(name: str, has_jsx: bool) -> str:
    if name.startswith("use") and len(name) > 3 and name[3].isupper():
        return "Hook"
    if has_jsx and name[:1].isupper():
        return "Component"

    return "Function"


def build_entity(
    *,
    node: Node,
    source: bytes,
    name: str,
    signature: str,
    code_type: str,
    context: dict[str, Any],
    docstring: str = "",
    snippet: str = "",
    decorators: list[str] | None = None,
    modifiers: list[str] | None = None,
    exported: bool = False,
    default_export: bool = False,
) -> dict[str, Any]:
    decorators = decorators or []
    modifiers = modifiers or []

    file_path = context.get("file_path", "")
    file_name = Path(file_path).name if file_path else ""

    symbol_path = context.get("symbol_path", name)

    return {
        "name": name,
        "symbol_path": symbol_path,
        "signature": signature,
        "code_type": code_type,
        "docstring": docstring,
        "line_from": node.start_point[0] + 1,
        "line_to": node.end_point[0] + 1,
        "snippet": snippet,
        "context": {
            "module": context.get("module", ""),
            "file_path": file_path,
            "file_name": file_name,
            "struct_name": context.get("class_name", ""),
            "parent_symbol": context.get("parent_symbol", ""),
            "decorators": decorators,
            "modifiers": modifiers,
            "exported": exported,
            "default_export": default_export,
            "framework": context.get("framework", "typescript"),
        },
    }


def parse_arrow_entity(
    *,
    node: Node,
    source: bytes,
    context: dict[str, Any],
    decorators: list[str],
    modifiers: list[str],
) -> dict[str, Any] | None:
    name = collect_names(node, source, NAME_CHILD_TYPES.get(node.type, set()))
    if not name:
        return None

    arrow = next(
        (child for child in node.children if child.type == "arrow_function"), None
    )
    if arrow is None:
        return None

    signature = get_arrow_signature(node, arrow, source)
    has_jsx = has_jsx_descendant(arrow, source)
    code_type = classify_function(name, has_jsx)

    symbol_path = (
        f"{context.get('class_name', '')}.{name}" if context.get("class_name") else name
    )

    snippet = get_text(node, source)

    return build_entity(
        node=node,
        source=source,
        name=name,
        signature=signature,
        code_type=code_type if code_type != "Function" else "ArrowFunction",
        context={
            **context,
            "symbol_path": symbol_path,
            "framework": infer_framework(
                code_type,
                decorators,
                has_jsx,
                context.get("imports", []),
            ),
        },
        docstring=leading_comment_block(source, node.start_point[0] + 1),
        snippet=snippet,
        decorators=decorators,
        modifiers=modifiers,
        exported=context.get("exported", False),
        default_export=context.get("default_export", False),
    )


def parse_field_entity(
    *,
    node: Node,
    source: bytes,
    context: dict[str, Any],
    decorators: list[str],
    modifiers: list[str],
) -> dict[str, Any] | None:
    if any(child.type == "arrow_function" for child in node.children):
        return None

    name = collect_names(node, source, NAME_CHILD_TYPES.get(node.type, set()))
    if not name:
        return None

    raw = compact_ws(get_text(node, source))
    has_jsx = has_jsx_descendant(node, source)

    parent_kind = context.get("parent_kind", "")
    field_type = "TypeField" if parent_kind in {"Interface", "TypeAlias"} else "Field"

    symbol_path = (
        f"{context.get('class_name', '')}.{name}" if context.get("class_name") else name
    )

    return build_entity(
        node=node,
        source=source,
        name=name,
        signature=raw.split("=", 1)[0].strip(),
        code_type=field_type,
        context={
            **context,
            "symbol_path": symbol_path,
            "parent_symbol": context.get("class_name", ""),
            "framework": infer_framework(
                field_type,
                decorators,
                has_jsx,
                context.get("imports", []),
            ),
        },
        docstring=leading_comment_block(source, node.start_point[0] + 1),
        snippet=get_text(node, source),
        decorators=decorators,
        modifiers=modifiers,
        exported=context.get("exported", False),
        default_export=context.get("default_export", False),
    )


def walk_tree(
    node: Node,
    source: bytes,
    entities: list[dict[str, Any]],
    context: dict[str, Any],
) -> None:
    if node.type == "export_statement":
        export_text = get_text(node, source)
        export_context = {
            **context,
            "exported": True,
            "default_export": "default" in export_text.split(),
        }

        for child in node.children:
            if child.type in {
                "class_declaration",
                "function_declaration",
                "interface_declaration",
                "type_alias_declaration",
                "enum_declaration",
                "lexical_declaration",
            }:
                walk_tree(child, source, entities, export_context)
            else:
                walk_tree(child, source, entities, context)

        return

    if node.type == "class_declaration":
        decorators = dedupe(collect_all_decorators(node, source))
        modifiers = collect_modifiers(node, source)
        name = collect_names(node, source, NAME_CHILD_TYPES["class_declaration"])
        if not name:
            name = "anonymous"

        has_jsx = has_jsx_descendant(node, source)
        code_type = classify_class(name, decorators, has_jsx)
        signature = get_signature(node, source)

        class_context = {
            **{
                k: v
                for k, v in context.items()
                if k not in {"exported", "default_export"}
            },
            "class_name": name,
            "parent_symbol": "",
            "symbol_path": name,
            "decorators": decorators,
            "framework": infer_framework(
                code_type,
                decorators,
                has_jsx,
                context.get("imports", []),
            ),
        }

        entities.append(
            build_entity(
                node=node,
                source=source,
                name=name,
                signature=signature,
                code_type=code_type,
                context=class_context,
                docstring=leading_comment_block(source, node.start_point[0] + 1),
                snippet=signature,
                decorators=decorators,
                modifiers=modifiers,
                exported=context.get("exported", False),
                default_export=context.get("default_export", False),
            )
        )

        for child in node.children:
            walk_tree(child, source, entities, class_context)

        return

    if node.type in {
        "function_declaration",
        "interface_declaration",
        "type_alias_declaration",
        "enum_declaration",
    }:
        decorators = dedupe(collect_all_decorators(node, source))
        modifiers = collect_modifiers(node, source)
        name = collect_names(node, source, NAME_CHILD_TYPES[node.type])
        if not name:
            name = "anonymous"

        signature = get_signature(node, source)
        has_jsx = has_jsx_descendant(node, source)
        code_type = {
            "function_declaration": classify_function(name, has_jsx),
            "interface_declaration": "Interface",
            "type_alias_declaration": "TypeAlias",
            "enum_declaration": "Enum",
        }[node.type]

        symbol_path = (
            f"{context.get('class_name', '')}.{name}"
            if context.get("class_name")
            else name
        )

        context2 = {
            **context,
            "parent_symbol": context.get("class_name", ""),
            "symbol_path": symbol_path,
            "decorators": decorators,
            "parent_kind": code_type,
            "framework": infer_framework(
                code_type,
                decorators,
                has_jsx,
                context.get("imports", []),
            ),
        }

        entities.append(
            build_entity(
                node=node,
                source=source,
                name=name,
                signature=signature,
                code_type=code_type,
                context=context2,
                docstring=leading_comment_block(source, node.start_point[0] + 1),
                snippet=signature
                if code_type in CLASSISH_TYPES
                else get_text(node, source),
                decorators=decorators,
                modifiers=modifiers,
                exported=context.get("exported", False),
                default_export=context.get("default_export", False),
            )
        )

    if node.type == "method_definition":
        decorators = dedupe(
            collect_all_decorators(node, source)
            + collect_parameter_decorators(node, source)
        )
        modifiers = collect_modifiers(node, source)
        name = collect_names(node, source, NAME_CHILD_TYPES["method_definition"])
        if not name:
            name = "anonymous"

        has_jsx = has_jsx_descendant(node, source)
        node_text = compact_ws(get_text(node, source))

        code_type = "Method"
        if node_text.startswith("get "):
            code_type = "Getter"
        elif node_text.startswith("set "):
            code_type = "Setter"
        elif name == "constructor":
            code_type = "Constructor"
        elif has_jsx and name[:1].isupper():
            code_type = "Component"

        if (
            code_type == "Constructor"
            and compact_ws(get_text(node, source)) == "constructor() {}"
        ):
            return

        symbol_path = (
            f"{context.get('class_name', '')}.{name}"
            if context.get("class_name")
            else name
        )

        entities.append(
            build_entity(
                node=node,
                source=source,
                name=name,
                signature=get_signature(node, source),
                code_type=code_type,
                context={
                    **context,
                    "parent_symbol": context.get("class_name", ""),
                    "symbol_path": symbol_path,
                    "decorators": decorators,
                    "framework": infer_framework(
                        code_type,
                        decorators,
                        has_jsx,
                        context.get("imports", []),
                    ),
                },
                docstring=leading_comment_block(source, node.start_point[0] + 1),
                snippet=get_text(node, source),
                decorators=decorators,
                modifiers=modifiers,
                exported=context.get("exported", False),
                default_export=context.get("default_export", False),
            )
        )

    if node.type in FIELD_NODE_TYPES:
        decorators = dedupe(collect_all_decorators(node, source))
        modifiers = collect_modifiers(node, source)

        field_entity = parse_field_entity(
            node=node,
            source=source,
            context=context,
            decorators=decorators,
            modifiers=modifiers,
        )

        if field_entity is not None:
            entities.append(field_entity)

    if node.type in {
        "variable_declarator",
        "public_field_definition",
        "field_definition",
    }:
        decorators = dedupe(collect_all_decorators(node, source))
        modifiers = collect_modifiers(node, source)
        has_jsx = has_jsx_descendant(node, source)

        arrow_entity = parse_arrow_entity(
            node=node,
            source=source,
            context={
                **context,
                "symbol_path": (
                    f"{context.get('class_name', '')}.{collect_names(node, source, NAME_CHILD_TYPES.get(node.type, set()))}"
                    if context.get("class_name")
                    else collect_names(
                        node, source, NAME_CHILD_TYPES.get(node.type, set())
                    )
                ),
                "parent_symbol": context.get("class_name", ""),
                "framework": infer_framework(
                    "ArrowFunction",
                    decorators,
                    has_jsx,
                    context.get("imports", []),
                ),
            },
            decorators=decorators,
            modifiers=modifiers,
        )

        if arrow_entity is not None:
            entities.append(arrow_entity)

    for child in node.children:
        walk_tree(child, source, entities, context)

    return


def collect_typescript_entities(
    code: str,
    file_path: str = "",
    lang: str = "typescript",
) -> list[dict[str, Any]]:
    _JSX_CACHE.clear()

    kind = normalize_lang(lang)
    parser = get_parser(kind)
    source = code.encode("utf-8")
    tree = parser.parse(source)
    root = tree.root_node

    imports = collect_file_imports(root, source)
    module_name = Path(file_path).parent.name or Path(file_path).stem or "typescript"

    base_context: dict[str, Any] = {
        "module": module_name,
        "file_path": file_path,
        "imports": imports,
        "decorators": [],
        "parent_symbol": "",
        "class_name": "",
        "symbol_path": "",
        "exported": False,
        "default_export": False,
        "framework": "typescript",
    }

    entities: list[dict[str, Any]] = []
    walk_tree(root, source, entities, base_context)

    # safety dedupe in case parser grammar changes or nested traversal evolves
    seen: set[tuple[str, str, int, int]] = set()
    unique: list[dict[str, Any]] = []

    for item in entities:
        key = (
            item.get("name", ""),
            item.get("code_type", ""),
            int(item.get("line_from", 0)),
            int(item.get("line_to", 0)),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)

    unique.sort(key=lambda item: (item["line_from"], item["line_to"]))
    return unique


if __name__ == "__main__":
    from test_code import typescript_test_code

    payloads = collect_typescript_entities(
        typescript_test_code,
        file_path="src/userService.ts",
        lang="tsx",
    )
    print(json.dumps(payloads, indent=2, ensure_ascii=False))
