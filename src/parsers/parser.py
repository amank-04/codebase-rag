# src/parsers/parser.py
from pathlib import Path
from typing import List

from src.core.logger import get_logger
from src.parsers.models import ParsedChunk

# Assuming you have your custom AST parser somewhere:
from src.parsers.typescript.parser import TypeScriptParser
from src.parsers.utils import sanitize_html_for_rag

logger = get_logger(__name__)


class GlobalParser:
    def __init__(self):
        # Initialize specialized parsers once to save memory
        self.ts_parser = TypeScriptParser()

        # Map extensions to their canonical languages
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

        # 1. Route to Tree-Sitter (AST Parsing)
        if language in ["typescript", "javascript"]:
            return self._parse_ast(file_path, content, language)

        # 2. Route to DOM parsing
        elif language == "html":
            return self._parse_html(file_path, content)

        # 3. Route to Markdown chunking
        elif language == "markdown":
            return self._parse_markdown(file_path, content)

        # 4. Fallback (Basic chunking for unknown/text files like .yaml)
        else:
            return self._parse_raw(file_path, content, language)

    # --- Strategy Implementations ---

    def _parse_ast(self, file_path: str, content: str, language: str):
        chunks = []
        try:
            # Your parser returns a list of EntityPayload objects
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
                        # MAP THE RICH METADATA HERE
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
        # For markdown, you usually split by Header tags (##) so the LLM gets context per section
        # Keeping it simple as one document here, but you can expand this!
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
        # You could implement token-based LangChain splitters here if needed.
        return [
            ParsedChunk(
                file_path=file_path,
                language=language,
                code_type="raw_text",
                name=Path(file_path).name,
                parent="",
                code=content[:8192],  # Safety truncate to fit Nomic's context window
            )
        ]
