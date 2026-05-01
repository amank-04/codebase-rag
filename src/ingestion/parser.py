from llama_index.core.node_parser.text.code import CodeSplitter
from tree_sitter_languages import get_parser

from core.config import Config
from core.logger import get_logger

logger = get_logger(__name__)


def code_parser(code: str, lang: str) -> list[str]:
    # 1. AST parsing (best quality)
    chunks = ast_parse(code, lang)
    if chunks:
        return chunks

    # 2. CodeSplitter (good fallback)
    chunks = code_splitter_parse(code, lang)
    if chunks:
        return chunks

    # 3. Final fallback (guaranteed)
    return fallback_split(code)


def ast_parse(code: str, lang: str):
    chunks: list[str] = []

    try:
        parser = get_parser(lang)
        tree = parser.parse(bytes(code, "utf-8"))
        root = tree.root_node

        for node in root.children:
            if node.type in ["function_definition", "class_definition"]:
                chunk = code[node.start_byte : node.end_byte]
                chunks.append(chunk)
    except Exception as e:
        logger.error(e)

    return chunks


def code_splitter_parse(code: str, lang: str) -> list[str]:
    try:
        splitter = CodeSplitter(
            language=lang,
            count_mode="token",
            max_tokens=Config.chunk_size,
            chunk_lines=Config.chunk_lines,
            chunk_lines_overlap=Config.lines_overlap,
        )

        return splitter.split_text(code)

    except Exception as e:
        logger.error(e)
        return []


def fallback_split(code: str, chunk_size=400, overlap=50) -> list[str]:
    words = code.split()
    chunks: list[str] = []

    for i in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[i : i + chunk_size]))

    return chunks
