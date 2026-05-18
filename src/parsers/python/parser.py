from typing import Dict, List

from tree_sitter import Node
from tree_sitter_python import language

from src.parsers.base import BaseLangParser, EntityContext, EntityPayload
from src.parsers.python.queries import DOCSTRING_QUERY, ENTITY_QUERY


class PythonParser(BaseLangParser):
    def __init__(self):
        super().__init__(lang_name="python", grammar=language())

    def _load_queries(self) -> Dict[str, str]:
        return {
            "entities": ENTITY_QUERY,
            "docstring": DOCSTRING_QUERY,
        }

    def _extract_docstring(self, node: Node, source: bytes) -> str:
        """Looks at the first few children of a body block to extract a docstring."""
        body_node = node.child_by_field_name("body")
        if not body_node or not body_node.children:
            return ""

        # Check the first statement in the block
        first_child = body_node.children[0]
        if first_child.type == "expression_statement":
            captures = self.run_query("docstring", first_child)
            if "docstring" in captures and captures["docstring"]:
                raw_doc = self.get_text(captures["docstring"][0], source)
                # Remove triple quotes or single quotes
                return raw_doc.strip(" '\"")
        return ""

    def _get_decorators(self, node: Node, source: bytes) -> List[str]:
        """Extracts decorator names if the node is nested in a decorated_definition."""
        decorators = []
        parent = node.parent
        if parent and parent.type == "decorated_definition":
            for child in parent.children:
                if child.type == "decorator":
                    raw = self.get_text(child, source).split("(")[0]
                    decorators.append(raw.replace("@", "").strip())
        return decorators

    def _is_standalone_chunk(self, node: Node) -> bool:
        """Walks up the AST to prevent over-extracting nested functions inside other functions."""
        current = node.parent
        while current:
            if current.type == "function_definition":
                return False
            current = current.parent
        return True

    def extract_entities(
        self, tree: Node, source: bytes, file_path: str
    ) -> List[EntityPayload]:
        entities: List[EntityPayload] = []
        captures = self.run_query("entities", tree)

        def_nodes = []
        name_map = {}

        # First pass: map nodes and find metadata boundaries
        for capture_name, nodes in captures.items():
            for node in nodes:
                if capture_name.endswith(".def"):
                    # Handle tree-sitter structure where decorators wrap the definition
                    target_node = node
                    if node.type == "decorated_definition":
                        # Find the actual structural block underneath the decorator
                        inner = next(
                            (
                                c
                                for c in node.children
                                if c.type in ("function_definition", "class_definition")
                            ),
                            None,
                        )
                        if inner:
                            target_node = inner
                        else:
                            continue

                    if (
                        self._is_standalone_chunk(target_node)
                        and target_node not in def_nodes
                    ):
                        def_nodes.append(target_node)
                        name_map[target_node] = {
                            "type": target_node.type.split("_")[0],
                            "name_node": None,
                        }

                elif capture_name.endswith(".name"):
                    parent_def = node.parent
                    if parent_def in name_map:
                        name_map[parent_def]["name_node"] = node

        # Second pass: Build structural payloads
        for node in def_nodes:
            data = name_map[node]
            ent_type = data["type"]
            name_node = data["name_node"]

            name = (
                self.get_text(name_node, source)
                if name_node
                else f"Anonymous_{ent_type}"
            )

            # If it's a decorated block, grab the full snippet including decorators
            snippet_node = (
                node.parent
                if (node.parent and node.parent.type == "decorated_definition")
                else node
            )
            snippet = self.get_text(snippet_node, source)

            # Extract docstring and syntax traits
            docstring = self._extract_docstring(node, source)
            decorators = self._get_decorators(node, source)

            lines = snippet.split("\n")
            signature = lines[0].strip() if lines else snippet

            # Establish relative module scope parentage
            parent_name = ""
            current = node.parent
            while current:
                if current.type == "class_definition":
                    if current in name_map and name_map[current]["name_node"]:
                        parent_name = self.get_text(
                            name_map[current]["name_node"], source
                        )
                    break
                current = current.parent

            symbol_path = f"{parent_name}.{name}" if parent_name else name

            context = EntityContext(
                file_path=file_path,
                parent_symbol=parent_name,
                framework="python",
                decorators=decorators,
                modifiers=["async"] if "async def" in signature else [],
                exported=not name.startswith(
                    "_"
                ),  # Pythonic private convention fallback
            )

            entities.append(
                EntityPayload(
                    name=name,
                    symbol_path=symbol_path,
                    signature=signature,
                    code_type=ent_type.capitalize(),
                    docstring=docstring,
                    line_from=snippet_node.start_point[0] + 1,
                    line_to=snippet_node.end_point[0] + 1,
                    snippet=snippet,
                    context=context,
                )
            )

        return entities
