import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List

from pydantic import BaseModel, Field
from tree_sitter import Language, Node, Parser


class EntityContext(BaseModel):
    """Contextual metadata attached to each parsed code entity."""

    file_path: str = ""
    parent_symbol: str = ""
    decorators: List[str] = Field(default_factory=list)
    modifiers: List[str] = Field(default_factory=list)
    exported: bool = False
    default_export: bool = False
    # Empty string means "no specific framework detected"
    framework: str = ""


class EntityPayload(BaseModel):
    """Strictly typed payload representing a single parsed code chunk."""

    name: str
    symbol_path: str
    signature: str
    code_type: str
    docstring: str = ""
    line_from: int
    line_to: int
    snippet: str
    context: EntityContext = Field(default_factory=EntityContext)


class BaseLangParser(ABC):
    """Abstract base class for all language-specific AST parsers."""

    def __init__(self, lang_name: str, grammar: Any) -> None:
        self.lang_name = lang_name
        self.language = Language(grammar)
        self.parser = Parser(self.language)
        self.queries = self._load_queries()

    @abstractmethod
    def _load_queries(self) -> Dict[str, str]:
        """Must return a dict mapping query names to S-expression strings."""

    @abstractmethod
    def extract_entities(
        self, tree: Node, source: bytes, file_path: str
    ) -> List[EntityPayload]:
        """Language-specific logic to map Tree-sitter captures to EntityPayloads."""

    def parse(self, code: str, file_path: str = "") -> List[EntityPayload]:
        """Parses source code and returns deduplicated, sorted entity payloads."""
        source_bytes = code.encode("utf-8")
        tree = self.parser.parse(source_bytes)
        entities = self.extract_entities(tree.root_node, source_bytes, file_path)
        return self._dedupe_entities(entities)

    # --- Shared utilities ---

    def get_text(self, node: Node, source: bytes) -> str:
        """Safely extracts UTF-8 text from a tree-sitter node."""
        return source[node.start_byte: node.end_byte].decode("utf-8", errors="ignore")

    def compact_ws(self, text: str) -> str:
        """Collapses runs of whitespace to a single space."""
        return re.sub(r"\s+", " ", text).strip()

    def run_query(self, query_key: str, node: Node) -> Dict[str, List[Node]]:
        """Executes a named tree-sitter query against a node."""
        query_str = self.queries.get(query_key)
        if not query_str:
            return {}
        query = self.language.query(query_str)
        return query.captures(node)

    def _dedupe_entities(self, entities: List[EntityPayload]) -> List[EntityPayload]:
        """Removes duplicate entities (same path + type + line range) and sorts by line."""
        seen: set[tuple] = set()
        unique: list[EntityPayload] = []
        for entity in entities:
            key = (entity.symbol_path, entity.code_type, entity.line_from, entity.line_to)
            if key not in seen:
                seen.add(key)
                unique.append(entity)

        unique.sort(key=lambda e: (e.line_from, e.line_to))
        return unique
