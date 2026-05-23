from typing import Any, Dict, List, Tuple

from tree_sitter import Node
from tree_sitter_java import language

from src.parsers.base import BaseLangParser, EntityContext, EntityPayload
from src.parsers.java.queries import ENTITY_QUERY


class JavaParser(BaseLangParser):
    def __init__(self):
        super().__init__(lang_name="java", grammar=language())

    def _load_queries(self) -> Dict[str, str]:
        return {"entities": ENTITY_QUERY}

    def _extract_javadoc(self, node: Node, source: bytes) -> str:
        """Extracts Javadoc which appears as a block_comment prior to the declaration."""
        # Check previous siblings for a block_comment
        sibling = node.prev_named_sibling
        while sibling:
            if sibling.type == "block_comment":
                raw_comment = self.get_text(sibling, source)
                if raw_comment.startswith("/**"):
                    # Clean up the Javadoc formatting
                    clean_lines = []
                    for line in raw_comment.split("\n"):
                        clean_line = line.strip().lstrip("/*").rstrip("*/").strip()
                        if clean_line:
                            clean_lines.append(clean_line)
                    return " ".join(clean_lines)
            elif sibling.type in ("modifiers", "marker_annotation", "annotation"):
                sibling = sibling.prev_named_sibling
                continue
            break
        return ""

    def _get_modifiers_and_annotations(
        self, node: Node, source: bytes
    ) -> Tuple[List[str], List[str]]:
        """Parses the modifiers node to extract both Java modifiers and Spring annotations."""
        modifiers = []
        annotations = []

        modifiers_node = node.child_by_field_name("modifiers")
        if modifiers_node:
            for child in modifiers_node.children:
                if child.type in ("marker_annotation", "annotation"):
                    # Extract just the annotation name (e.g., '@GetMapping("/api")' -> 'GetMapping')
                    name_node = child.child_by_field_name("name")
                    if name_node:
                        annotations.append(self.get_text(name_node, source))
                    else:
                        raw = self.get_text(child, source).split("(")[0]
                        annotations.append(raw.replace("@", "").strip())
                else:
                    modifiers.append(self.get_text(child, source))

        return modifiers, annotations

    def _classify_spring_entity(self, ent_type: str, annotations: List[str]) -> str:
        """Upgrades standard Java types into Spring Boot components based on annotations."""
        anno_set = set(annotations)
        if ent_type == "class":
            if "RestController" in anno_set or "Controller" in anno_set:
                return "Controller"
            if "Service" in anno_set:
                return "Service"
            if "Repository" in anno_set:
                return "Repository"
            if "Configuration" in anno_set:
                return "Configuration"
            if "Entity" in anno_set or "Table" in anno_set:
                return "Entity"
            if "Component" in anno_set:
                return "Component"

        if ent_type == "method":
            # Identify REST endpoints or Bean producers
            if any("Mapping" in a for a in anno_set):
                return "Endpoint"
            if "Bean" in anno_set:
                return "BeanProducer"

        return ent_type.capitalize()

    def _is_standalone_chunk(self, node: Node) -> bool:
        """Prevents extracting anonymous inner classes inside method bodies."""
        current = node.parent
        while current:
            if current.type in (
                "method_declaration",
                "constructor_declaration",
                "block",
            ):
                return False
            current = current.parent
        return True

    def extract_entities(
        self, tree: Node, source: bytes, file_path: str
    ) -> List[EntityPayload]:
        entities: List[EntityPayload] = []
        captures = self.run_query("entities", tree)

        def_nodes: List[Node] = []
        name_map: Dict[Node, Dict[str, Any]] = {}

        for capture_name, nodes in captures.items():
            for node in nodes:
                if capture_name.endswith(".def"):
                    if self._is_standalone_chunk(node) and node not in def_nodes:
                        def_nodes.append(node)
                        name_map[node] = {
                            "type": capture_name.split(".")[0],
                            "name_node": None,
                        }

                elif capture_name.endswith(".name"):
                    parent_def = node.parent
                    # Field declarations, the parent is variable_declarator
                    if parent_def and parent_def.type == "variable_declarator":
                        parent_def = parent_def.parent

                    if parent_def in name_map:
                        name_map[parent_def]["name_node"] = node

        for node in def_nodes:
            data = name_map[node]
            ent_type = data["type"]
            name_node = data["name_node"]

            name = (
                self.get_text(name_node, source)
                if name_node
                else f"Anonymous_{ent_type}"
            )
            snippet = self.get_text(node, source)

            # Metadata extraction
            docstring = self._extract_javadoc(node, source)
            modifiers, annotations = self._get_modifiers_and_annotations(node, source)
            code_type = self._classify_spring_entity(ent_type, annotations)

            lines = snippet.split("\n")
            signature = lines[0].strip() if lines else snippet
            if "{" in signature:
                signature = signature.split("{")[0].strip()

            # Parent hierarchy mapping
            parent_name = ""
            current = node.parent
            while current:
                if current.type in (
                    "class_declaration",
                    "interface_declaration",
                    "enum_declaration",
                ):
                    if current in name_map and name_map[current]["name_node"]:
                        parent_name = self.get_text(
                            name_map[current]["name_node"], source
                        )
                    break
                current = current.parent

            symbol_path = f"{parent_name}.{name}" if parent_name else name

            # Determine framework context
            framework = "spring-boot" if annotations else "java"

            context = EntityContext(
                file_path=file_path,
                parent_symbol=parent_name,
                framework=framework,
                modifiers=modifiers,
                decorators=annotations,
                exported="public" in modifiers,
            )

            entities.append(
                EntityPayload(
                    name=name,
                    symbol_path=symbol_path,
                    signature=signature,
                    code_type=code_type,
                    docstring=docstring,
                    line_from=node.start_point[0] + 1,
                    line_to=node.end_point[0] + 1,
                    snippet=snippet,
                    context=context,
                )
            )

        return entities
