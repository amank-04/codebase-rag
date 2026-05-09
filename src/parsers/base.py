import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List

from pydantic import BaseModel, Field
from tree_sitter import Language, Node, Parser


class EntityContext(BaseModel):
    """Contextual metadata for the vector database."""

    file_path: str = ""
    parent_symbol: str = ""
    decorators: List[str] = Field(default_factory=list)
    modifiers: List[str] = Field(default_factory=list)
    exported: bool = False
    default_export: bool = False
    framework: str = "typescript"


class EntityPayload(BaseModel):
    """Strictly typed payload representing a parsed code chunk."""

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
    """
    Abstract Base Class for language-specific RAG parsers.
    Delegates AST traversal to Tree-sitter C-level queries.
    """

    def __init__(self, lang_name: str, grammar: Any):
        self.lang_name = lang_name
        self.language = Language(grammar)
        self.parser = Parser(self.language)
        self.queries = self._load_queries()

    @abstractmethod
    def _load_queries(self) -> Dict[str, str]:
        """
        Must return a dictionary mapping query names to S-expression strings.
        Example: {"entities": "(class_declaration) @class"}
        """
        pass

    @abstractmethod
    def extract_entities(
        self, tree: Node, source: bytes, file_path: str
    ) -> List[EntityPayload]:
        """
        Language-specific logic to map query captures to EntityPayload models.
        """
        pass

    def parse(self, code: str, file_path: str = "") -> List[EntityPayload]:
        """Parses the source code and returns validated entity payloads."""
        source_bytes = code.encode("utf-8")
        tree = self.parser.parse(source_bytes)

        entities = self.extract_entities(tree.root_node, source_bytes, file_path)
        return self._dedupe_entities(entities)

    # --- Shared Utilities ---

    def get_text(self, node: Node, source: bytes) -> str:
        """Safely extracts text from a tree-sitter node."""
        return source[node.start_byte : node.end_byte].decode("utf-8", errors="ignore")

    def compact_ws(self, text: str) -> str:
        """Removes excessive whitespace for cleaner signatures/snippets."""
        return re.sub(r"\s+", " ", text).strip()

    def run_query(self, query_key: str, node: Node) -> Dict[str, List[Node]]:
        """Executes a pre-compiled tree-sitter query against a node."""
        query_str = self.queries.get(query_key)
        if not query_str:
            return {}

        query = self.language.query(query_str)
        return query.captures(node)

    def _dedupe_entities(self, entities: List[EntityPayload]) -> List[EntityPayload]:
        """Safety deduplication based on symbol path and line numbers."""
        seen = set()
        unique = []
        for entity in entities:
            key = (
                entity.symbol_path,
                entity.code_type,
                entity.line_from,
                entity.line_to,
            )
            if key not in seen:
                seen.add(key)
                unique.append(entity)

        unique.sort(key=lambda item: (item.line_from, item.line_to))
        return unique
