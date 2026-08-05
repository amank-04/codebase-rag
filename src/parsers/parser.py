import uuid
import logging
from pathlib import Path

from src.core.config import settings
from src.parsers.java.parser import JavaParser
from src.parsers.models import ParsedChunk
from src.parsers.python.parser import PythonParser
from src.parsers.typescript.parser import TypeScriptParser
from src.parsers.utils import sanitize_html_for_rag

logger = logging.getLogger(__name__)

EXTENSION_MAP = {
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".java": "java",
    ".py": "python",
    ".html": "html",
    ".md": "markdown",
}


class GlobalParser:
    def __init__(self):
        self.ts_parser = TypeScriptParser()
        self.py_parser = PythonParser()
        self.java_parser = JavaParser()

    def _generate_chunk_id(self, *identifiers) -> str:
        """Generates a deterministic UUID from the chunk's structural identity."""
        unique_string = "|".join(str(i) for i in identifiers)
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_string))

    def parse_file(self, file_path: str, content: str) -> list[ParsedChunk]:
        """Routes the file to the correct parsing strategy."""
        if not content.strip():
            return []

        ext = Path(file_path).suffix.lower()
        language = EXTENSION_MAP.get(ext, "unknown")

        parsers = {
            "typescript": lambda: self._parse_ast(self.ts_parser, file_path, content, language),
            "javascript": lambda: self._parse_ast(self.ts_parser, file_path, content, language),
            "python": lambda: self._parse_ast(self.py_parser, file_path, content, "python"),
            "java": lambda: self._parse_ast(self.java_parser, file_path, content, "java"),
            "html": lambda: self._parse_html(file_path, content),
            "markdown": lambda: self._parse_markdown(file_path, content),
        }

        parser_fn = parsers.get(language)
        if parser_fn:
            return parser_fn()
        return self._parse_raw(file_path, content, language)

    def _parse_ast(self, parser, file_path: str, content: str, language: str) -> list[ParsedChunk]:
        """Unified AST parsing for all Tree-sitter supported languages."""
        chunks = []
        try:
            for entity in parser.parse(content, file_path):
                chunk_id = self._generate_chunk_id(
                    file_path, entity.code_type, entity.context.parent_symbol, entity.name
                )
                metadata = {
                    "signature": entity.signature,
                    "docstring": entity.docstring,
                    "line_from": entity.line_from,
                    "line_to": entity.line_to,
                    "decorators": entity.context.decorators,
                }
                if hasattr(entity.context, "exported"):
                    metadata["exported"] = entity.context.exported

                chunks.append(ParsedChunk(
                    chunk_id=chunk_id,
                    file_path=file_path,
                    language=language,
                    code_type=entity.code_type,
                    name=entity.name,
                    parent=entity.context.parent_symbol,
                    code=entity.snippet,
                    metadata=metadata,
                ))
        except Exception as e:
            logger.error(f"AST parsing failed for {file_path}: {e}")
        return chunks

    def _parse_html(self, file_path: str, content: str) -> list[ParsedChunk]:
        try:
            clean_html = sanitize_html_for_rag(content)
            if clean_html:
                return [ParsedChunk(
                    chunk_id=self._generate_chunk_id(file_path, "template"),
                    file_path=file_path,
                    language="html",
                    code_type="template",
                    name=Path(file_path).name,
                    parent="",
                    code=clean_html,
                )]
        except Exception as e:
            logger.error(f"HTML parsing failed for {file_path}: {e}")
        return []

    def _parse_markdown(self, file_path: str, content: str) -> list[ParsedChunk]:
        return [ParsedChunk(
            chunk_id=self._generate_chunk_id(file_path, "markdown"),
            file_path=file_path,
            language="markdown",
            code_type="documentation",
            name=Path(file_path).name,
            parent="",
            code=content,
        )]

    def _parse_raw(self, file_path: str, content: str, language: str) -> list[ParsedChunk]:
        return [ParsedChunk(
            chunk_id=self._generate_chunk_id(file_path, "raw_text"),
            file_path=file_path,
            language=language,
            code_type="raw_text",
            name=Path(file_path).name,
            parent="",
            code=content[:settings.context_size],
        )]
