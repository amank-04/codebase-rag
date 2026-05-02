from tree_sitter_languages import get_parser

from core.logger import get_logger
from utils.langs import FUNCTION_TYPES, normalize_lang

logger = get_logger(__name__)


def code_parser(code: str, lang: str, file_path: str = "") -> list[str]:
    lang_norm = normalize_lang(lang)

    logger.info(f"🔍 Parsing file={file_path} lang={lang_norm} size={len(code)} chars")

    # AST parsing
    chunks = ast_parse(code, lang_norm, file_path)
    if chunks:
        logger.info(f"✅ AST success file={file_path} chunks={len(chunks)}")
        return chunks

    # fallback
    logger.warning(f"⚠️ AST failed → fallback used file={file_path} lang={lang_norm}")

    chunks = fallback_split(code)

    logger.info(f"🧩 Fallback chunks file={file_path} chunks={len(chunks)}")

    return chunks


def ast_parse(code: str, lang: str, file_path: str):
    chunks: list[str] = []

    try:
        parser = get_parser(lang)
    except Exception as e:
        logger.warning(
            f"⚠️ Parser init failed file={file_path} lang={lang} error={str(e)}"
        )
        return []

    try:
        tree = parser.parse(code.encode())
        root = tree.root_node

        types = FUNCTION_TYPES.get(lang, [])

        if not types:
            logger.warning(
                f"⚠️ No AST node types configured file={file_path} lang={lang}"
            )
            return []

        nodes_checked = 0

        stack = [root]

        while stack:
            node = stack.pop()

            if node.type in types:
                chunk = code[node.start_byte : node.end_byte]
                # skip the tiny chunks
                if len(chunk.split()) > 20:
                    chunks.append(chunk)

            stack.extend(node.children)

        logger.debug(
            f"AST stats file={file_path} nodes_checked={nodes_checked} chunks={len(chunks)}"
        )

    except Exception as e:
        logger.error(
            f"❌ AST parsing failed file={file_path} lang={lang} error={str(e)}"
        )

    return chunks


def fallback_split(code: str, chunk_size=400, overlap=50) -> list[str]:
    words = code.split()
    chunks: list[str] = []

    for i in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[i : i + chunk_size]))

    return chunks
