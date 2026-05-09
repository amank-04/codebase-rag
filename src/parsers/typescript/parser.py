from pprint import pprint
from typing import Dict, List

from tree_sitter import Node
from tree_sitter_typescript import language_tsx, language_typescript

from src.parsers.base import BaseLangParser, EntityContext, EntityPayload
from src.parsers.typescript.queries import (
    DECORATOR_QUERY,
    ENTITY_QUERY,
    IMPORT_QUERY,
    JSX_QUERY,
)
from src.parsers.typescript.test_code import typescript_test_code


class TypeScriptParser(BaseLangParser):
    def __init__(self, use_tsx: bool = False):
        grammar = language_tsx() if use_tsx else language_typescript()
        super().__init__(lang_name="tsx" if use_tsx else "typescript", grammar=grammar)

    def _load_queries(self) -> Dict[str, str]:
        queries = {
            "entities": ENTITY_QUERY,
            "imports": IMPORT_QUERY,
            "decorators": DECORATOR_QUERY,
        }

        if self.lang_name == "tsx":
            queries["jsx"] = JSX_QUERY

        return queries

    def _infer_framework(self, source: bytes, tree: Node) -> str:
        captures = self.run_query("imports", tree)
        import_nodes = captures.get("import.source", [])
        import_blob = " ".join(self.get_text(node, source) for node in import_nodes)

        if "@angular/" in import_blob:
            return "angular"
        if "@nestjs/" in import_blob:
            return "nestjs"
        if self.lang_name == "tsx" or "react" in import_blob:
            return "react"
        return "typescript"

    def _get_modifiers(self, node: Node, source: bytes) -> List[str]:
        """Safely extracts modifiers by checking direct children tokens."""
        modifiers = []
        VALID_MODIFIERS = {
            "async",
            "public",
            "private",
            "protected",
            "readonly",
            "static",
            "abstract",
        }

        for child in node.children:
            raw_text = self.get_text(child, source).strip()

            if raw_text == "*":
                modifiers.append("generator")
            elif raw_text in VALID_MODIFIERS or child.type in VALID_MODIFIERS:
                modifiers.append(raw_text)

        return list(set(modifiers))

    def _get_decorators(self, node: Node, source: bytes) -> List[str]:
        """Safely extracts decorators without searching the deep subtree."""
        decorators = []

        # 1. Wrap in list() to ensure we don't mutate tree-sitter's internal list
        nodes_to_check = list(node.children)

        # 2. Catch decorators wrapped around exported classes
        if node.parent and node.parent.type == "export_statement":
            nodes_to_check = node.parent.children + nodes_to_check

        # 3. Catch ALL stacked decorators that parse as previous siblings
        sibling = node.prev_named_sibling
        while sibling and sibling.type == "decorator":
            nodes_to_check.append(sibling)
            sibling = sibling.prev_named_sibling

        # 4. Extract and clean names
        for child in nodes_to_check:
            if child.type == "decorator":
                raw = self.get_text(child, source)
                # Removes '@' and any configuration objects/parentheses
                clean_name = raw.split("(")[0].replace("@", "").strip()
                decorators.append(clean_name)

        return list(set(decorators))

    def _has_jsx(self, node: Node) -> bool:
        captures = self.run_query("jsx", node)
        return len(captures.get("jsx", [])) > 0

    def _is_standalone_chunk(self, node: Node) -> bool:
        """
        Walks up the AST to prevent over-extraction.
        If a node is inside a function or method, it belongs to that function's chunk.
        """
        current = node.parent
        while current:
            if current.type in (
                "function_declaration",
                "method_definition",
                "arrow_function",
            ):
                return False
            current = current.parent
        return True

    def _classify_entity(
        self, ent_type: str, name: str, decorators: List[str], has_jsx: bool
    ) -> str:
        dec_set = set(decorators)

        if ent_type == "class":
            if "Injectable" in dec_set:
                return "Service"
            if "Component" in dec_set:
                return "Component"
            if "Directive" in dec_set:
                return "Directive"
            if "Pipe" in dec_set:
                return "Pipe"
            if "Controller" in dec_set:
                return "Controller"
            if "Module" in dec_set:
                return "Module"
            if has_jsx and name[:1].isupper():
                return "Component"
            return "Class"

        if ent_type in ("function", "arrow"):
            if name.startswith("use") and len(name) > 3 and name.isupper():
                return "Hook"
            if has_jsx and name[:1].isupper():
                return "Component"
            return "ArrowFunction" if ent_type == "arrow" else "Function"

        if ent_type == "typealias":
            return "TypeAlias"

        control_flow_map = {
            "switch": "SwitchStatement",
            "forin": "ForInStatement",
            "while": "WhileStatement",
            "do": "DoStatement",
            "try": "TryStatement",
            "variable": "VariableDeclaration",
        }

        return control_flow_map.get(ent_type, ent_type.capitalize())

    def extract_entities(
        self, tree: Node, source: bytes, file_path: str
    ) -> List[EntityPayload]:
        entities: List[EntityPayload] = []

        framework = self._infer_framework(source, tree)

        captures = self.run_query("entities", tree)
        def_map = {}

        # Pass 1: Map all definition boundaries
        for capture_name, nodes in captures.items():
            for node in nodes:
                if capture_name.endswith(".def"):
                    # Only chunk if it's a top-level entity or class member
                    if self._is_standalone_chunk(node):
                        if node not in def_map:
                            def_map[node] = {
                                "type": capture_name.split(".")[0],
                                "name_node": None,
                            }

        for capture_name, nodes in captures.items():
            for node in nodes:
                if capture_name.endswith(".name"):
                    parent_def = node.parent

                    if not parent_def:
                        continue

                    if (
                        parent_def.type == "variable_declarator"
                        and parent_def.parent in def_map
                    ):
                        # Only bind if we haven't already bound a name (prevents inner variables from overwriting)
                        if def_map[parent_def.parent]["name_node"] is None:
                            def_map[parent_def.parent]["name_node"] = node

                    elif parent_def in def_map:
                        if def_map[parent_def]["name_node"] is None:
                            def_map[parent_def]["name_node"] = node

        # Pass 3: Construct Payloads
        for node, data in def_map.items():
            ent_type = data["type"]
            name_node = data["name_node"]

            name = (
                self.get_text(name_node, source)
                if name_node
                else f"Anonymous{ent_type.capitalize()}"
            )
            snippet = self.get_text(node, source)

            # Check if wrapped in an export statement
            is_exported = (
                node.parent is not None and node.parent.type == "export_statement"
            )

            decorators = self._get_decorators(node, source)
            modifiers = self._get_modifiers(node, source)
            has_jsx = self._has_jsx(node)

            lines = snippet.split("\n")
            signature = lines[0].strip() if lines else snippet
            if "{" in signature:
                signature = signature.split("{")[0].strip()

            code_type = self._classify_entity(ent_type, name, decorators, has_jsx)

            parent_name = ""
            current = node.parent
            while current:
                if current.type in ("class_declaration", "interface_declaration"):
                    # Run a quick query to get the name of the parent class
                    parent_captures = self.run_query("entities", current)
                    for cap_name, cap_nodes in parent_captures.items():
                        if (
                            cap_name.endswith(".name")
                            and len(cap_nodes) > 0
                            and cap_nodes[0].parent == current
                        ):
                            parent_name = self.get_text(cap_nodes[0], source)
                            break
                    break
                current = current.parent

            # Now build the symbol path
            symbol_path = f"{parent_name}.{name}" if parent_name else name

            context = EntityContext(
                file_path=file_path,
                parent_symbol=parent_name,
                framework=framework,
                modifiers=modifiers,
                decorators=decorators,
                exported=is_exported,  # Add Export Flag here!
                default_export="default" in snippet if is_exported else False,
            )

            entities.append(
                EntityPayload(
                    name=name,
                    symbol_path=symbol_path,
                    signature=signature,
                    code_type=code_type,
                    line_from=node.start_point[0] + 1,
                    line_to=node.end_point[0] + 1,
                    snippet=snippet,
                    context=context,
                )
            )

        return entities


if __name__ == "__main__":
    parser = TypeScriptParser()
    payloads = parser.parse(typescript_test_code)
    model_dicts = [p.model_dump() for p in payloads]
    pprint(model_dicts)
