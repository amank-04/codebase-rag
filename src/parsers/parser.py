# src/parsers/parser.py
import uuid
from pathlib import Path

from src.core.config import settings
from src.core.logger import get_logger
from src.parsers.java.parser import JavaParser
from src.parsers.models import ParsedChunk
from src.parsers.python.parser import PythonParser
from src.parsers.typescript.parser import TypeScriptParser
from src.parsers.utils import sanitize_html_for_rag

logger = get_logger(__name__)


class GlobalParser:
    def __init__(self):
        self.ts_parser = TypeScriptParser()
        self.py_parser = PythonParser()
        self.java_parser = JavaParser()

        self.EXTENSION_MAP = {
            ".ts": "typescript",
            ".tsx": "typescript",
            ".js": "javascript",
            ".jsx": "javascript",
            ".java": "java",
            ".py": "python",
            ".html": "html",
            ".md": "markdown",
        }

    def _generate_chunk_id(self, *identifiers) -> str:
        """
        Generates a deterministic UUID based on the chunk's structural identity.
        If the file content updates but the structure (path, name, etc.) remains
        the same, this guarantees the ID stays the same to overwrite in Qdrant.
        """
        unique_string = "|".join(str(i) for i in identifiers)
        # uuid5 requires a namespace and a string to generate a deterministic hash
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_string))

    def parse_file(self, file_path: str, content: str) -> list[ParsedChunk]:
        """Routes the file to the correct parsing strategy."""
        ext = Path(file_path).suffix.lower()
        language = self.EXTENSION_MAP.get(ext, "unknown")

        if not content.strip():
            return []

        #  Tree-Sitter (AST Parsing)
        if language in ["typescript", "javascript"]:
            return self._parse_typescript_ast(file_path, content, language)

        # Python
        elif language == "python":
            return self._parse_python_ast(file_path, content)

        # Java
        elif language == "java":
            return self._parse_java_ast(file_path, content)

        # DOM parsing
        elif language == "html":
            return self._parse_html(file_path, content)

        # Markdown chunking
        elif language == "markdown":
            return self._parse_markdown(file_path, content)

        # Fallback
        else:
            return self._parse_raw(file_path, content, language)

    def _parse_java_ast(self, file_path: str, content: str) -> list[ParsedChunk]:
        chunks = []
        try:
            extracted_entities = self.java_parser.parse(content, file_path)
            for entity in extracted_entities:
                chunk_id = self._generate_chunk_id(
                    file_path,
                    entity.code_type,
                    entity.context.parent_symbol,
                    entity.name,
                )
                chunks.append(
                    ParsedChunk(
                        chunk_id=chunk_id,
                        file_path=file_path,
                        language="java",
                        code_type=entity.code_type,
                        name=entity.name,
                        parent=entity.context.parent_symbol,
                        code=entity.snippet,
                        metadata={
                            "signature": entity.signature,
                            "docstring": entity.docstring,
                            "line_from": entity.line_from,
                            "line_to": entity.line_to,
                            "decorators": entity.context.decorators,
                        },
                    )
                )
        except Exception as e:
            logger.error(f"Java AST Parsing failed for {file_path}: {e}")
        return chunks

    def _parse_typescript_ast(self, file_path: str, content: str, language: str):
        chunks = []
        try:
            extracted_entities = self.ts_parser.parse(content, file_path)

            for entity in extracted_entities:
                chunk_id = self._generate_chunk_id(
                    file_path,
                    entity.code_type,
                    entity.context.parent_symbol,
                    entity.name,
                )

                chunks.append(
                    ParsedChunk(
                        chunk_id=chunk_id,
                        file_path=file_path,
                        language=language,
                        code_type=entity.code_type,
                        name=entity.name,
                        parent=entity.context.parent_symbol,
                        code=entity.snippet,
                        metadata={
                            "signature": entity.signature,
                            "docstring": entity.docstring,
                            "line_from": entity.line_from,
                            "line_to": entity.line_to,
                            "exported": entity.context.exported,
                            "decorators": entity.context.decorators,
                        },
                    )
                )
        except Exception as e:
            logger.error(f"AST Parsing failed for {file_path}: {e}")

        return chunks

    def _parse_python_ast(self, file_path: str, content: str) -> list[ParsedChunk]:
        chunks = []
        try:
            extracted_entities = self.py_parser.parse(content, file_path)
            for entity in extracted_entities:
                chunk_id = self._generate_chunk_id(
                    file_path,
                    entity.code_type,
                    entity.context.parent_symbol,
                    entity.name,
                )
                chunks.append(
                    ParsedChunk(
                        chunk_id=chunk_id,
                        file_path=file_path,
                        language="python",
                        code_type=entity.code_type,
                        name=entity.name,
                        parent=entity.context.parent_symbol,
                        code=entity.snippet,
                        metadata={
                            "signature": entity.signature,
                            "docstring": entity.docstring,
                            "line_from": entity.line_from,
                            "line_to": entity.line_to,
                            "decorators": entity.context.decorators,
                        },
                    )
                )
        except Exception as e:
            logger.error(f"Python AST Parsing failed for {file_path}: {e}")
        return chunks

    def _parse_html(self, file_path: str, content: str) -> list[ParsedChunk]:
        try:
            clean_html = sanitize_html_for_rag(content)
            if clean_html:
                chunk_id = self._generate_chunk_id(file_path, "template")
                return [
                    ParsedChunk(
                        chunk_id=chunk_id,
                        file_path=file_path,
                        language="html",
                        code_type="template",
                        name=Path(file_path).name,
                        parent="",
                        code=clean_html,
                    )
                ]
        except Exception as e:
            logger.error(f"HTML Parsing failed for {file_path}: {e}")
        return []

    def _parse_markdown(self, file_path: str, content: str) -> list[ParsedChunk]:
        chunk_id = self._generate_chunk_id(file_path, "markdown")
        return [
            ParsedChunk(
                chunk_id=chunk_id,
                file_path=file_path,
                language="markdown",
                code_type="documentation",
                name=Path(file_path).name,
                parent="",
                code=content,
            )
        ]

    def _parse_raw(
        self, file_path: str, content: str, language: str
    ) -> list[ParsedChunk]:
        """A simple fallback for things like configs, env templates, etc."""
        chunk_id = self._generate_chunk_id(file_path, "raw_text")
        return [
            ParsedChunk(
                chunk_id=chunk_id,
                file_path=file_path,
                language=language,
                code_type="raw_text",
                name=Path(file_path).name,
                parent="",
                code=content[: settings.context_size],
            )
        ]
