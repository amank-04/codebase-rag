# src/parsers/parser.py
from pathlib import Path
from typing import List

from src.core.config import Config
from src.core.logger import get_logger
from src.parsers.models import ParsedChunk
from src.parsers.typescript.parser import TypeScriptParser
from src.parsers.utils import sanitize_html_for_rag

logger = get_logger(__name__)


class GlobalParser:
    def __init__(self):
        self.ts_parser = TypeScriptParser()

        self.EXTENSION_MAP = {
            ".ts": "typescript",
            ".tsx": "typescript",
            ".js": "javascript",
            ".jsx": "javascript",
            ".py": "python",
            ".html": "html",
            ".md": "markdown",
        }

    def parse_file(self, file_path: str, content: str) -> List[ParsedChunk]:
        """Routes the file to the correct parsing strategy."""
        ext = Path(file_path).suffix.lower()
        language = self.EXTENSION_MAP.get(ext, "unknown")

        if not content.strip():
            return []

        #  Tree-Sitter (AST Parsing)
        if language in ["typescript", "javascript"]:
            return self._parse_ast(file_path, content, language)

        # DOM parsing
        elif language == "html":
            return self._parse_html(file_path, content)

        # Markdown chunking
        elif language == "markdown":
            return self._parse_markdown(file_path, content)

        # Fallback
        else:
            return self._parse_raw(file_path, content, language)

    def _parse_ast(self, file_path: str, content: str, language: str):
        chunks = []
        try:
            extracted_entities = self.ts_parser.parse(content, file_path)

            for entity in extracted_entities:
                chunks.append(
                    ParsedChunk(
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

    def _parse_html(self, file_path: str, content: str) -> List[ParsedChunk]:
        try:
            clean_html = sanitize_html_for_rag(content)
            if clean_html:
                return [
                    ParsedChunk(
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

    def _parse_markdown(self, file_path: str, content: str) -> List[ParsedChunk]:
        return [
            ParsedChunk(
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
    ) -> List[ParsedChunk]:
        """A simple fallback for things like configs, env templates, etc."""
        return [
            ParsedChunk(
                file_path=file_path,
                language=language,
                code_type="raw_text",
                name=Path(file_path).name,
                parent="",
                code=content[: Config.context_size],
            )
        ]
