import logging
import uuid
from pathlib import Path

from src.config import settings
from src.parsers.java.parser import JavaParser
from src.parsers.models import ParsedChunk
from src.parsers.python.parser import PythonParser
from src.parsers.typescript.parser import TypeScriptParser

logger = logging.getLogger(__name__)

EXTENSION_MAP = {
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "jsx",
    ".java": "java",
    ".py": "python",
}


class GlobalParser:
    """Routes source files to Tree-sitter AST parsers with overlapping text-chunk fallback."""

    def __init__(self):
        self.ts_parser = TypeScriptParser(use_tsx=False)
        self.tsx_parser = TypeScriptParser(use_tsx=True)
        self.py_parser = PythonParser()
        self.java_parser = JavaParser()

    def _generate_chunk_id(self, *identifiers) -> str:
        """Generates a deterministic UUID from the chunk's structural identity."""
        unique_string = "|".join(str(i) for i in identifiers)
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_string))

    def parse_file(self, file_path: str, content: str) -> list[ParsedChunk]:
        """Parses a file with AST where supported, falling back to overlapping text chunks."""
        if not content.strip():
            return []

        ext = Path(file_path).suffix.lower()
        language = EXTENSION_MAP.get(ext, ext.lstrip(".") or "text")

        ast_parsers = {
            "typescript": (self.ts_parser, "typescript"),
            "javascript": (self.ts_parser, "javascript"),
            "tsx": (self.tsx_parser, "typescript"),
            "jsx": (self.tsx_parser, "javascript"),
            "python": (self.py_parser, "python"),
            "java": (self.java_parser, "java"),
        }

        if language in ast_parsers:
            parser, canonical_lang = ast_parsers[language]
            chunks = self._parse_ast(parser, file_path, content, canonical_lang)
            if chunks:
                return chunks
            logger.info("AST yielded 0 entities for %s; falling back to text chunking", file_path)
            return self._chunk_text(file_path, content, canonical_lang, code_type="text_fallback")

        return self._chunk_text(file_path, content, language, code_type="raw_text")

    def _parse_ast(self, parser, file_path: str, content: str, language: str) -> list[ParsedChunk]:
        """Unified AST parsing for all Tree-sitter supported languages."""
        chunks: list[ParsedChunk] = []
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
        except Exception as exc:
            logger.warning("AST parsing failed for %s (%s); will fall back to text chunking", file_path, exc)
            return []
        return chunks

    def _chunk_text(
        self,
        file_path: str,
        content: str,
        language: str,
        code_type: str = "text_chunk",
    ) -> list[ParsedChunk]:
        """Splits non-AST or AST-fallback content into overlapping character windows."""
        # shortcut: character-window text splitter, upgrade to token-aware splitter if model context limits shrink
        text = content.strip()
        if not text:
            return []

        size = max(1, settings.chunk_size)
        overlap = min(max(0, settings.chunk_overlap), size - 1) if size > 1 else 0
        step = size - overlap

        chunks: list[ParsedChunk] = []
        file_name = Path(file_path).name
        start = 0
        idx = 0

        while start < len(content):
            end = min(start + size, len(content))
            if end < len(content):
                newline_pos = content.rfind("\n", start + step // 2, end)
                if newline_pos > start:
                    end = newline_pos + 1

            piece = content[start:end].strip()
            if piece:
                line_from = content.count("\n", 0, start) + 1
                line_to = content.count("\n", 0, end) + 1
                chunks.append(ParsedChunk(
                    chunk_id=self._generate_chunk_id(file_path, code_type, idx),
                    file_path=file_path,
                    language=language,
                    code_type=code_type,
                    name=f"{file_name}#part{idx + 1}",
                    parent="",
                    code=piece,
                    metadata={"line_from": line_from, "line_to": line_to},
                ))
                idx += 1

            if end >= len(content):
                break
            next_start = max(start + 1, end - overlap)
            start = next_start

        return chunks
