import hashlib

from tree_sitter_languages import get_parser

from core.logger import get_logger
from utils.langs import BLOCK_TYPE_MAP, RAG_BLOCKS, normalize_lang

logger = get_logger(__name__)


def get_node_name(node, code: str):
    for c in node.children:
        if c.type in ("identifier", "name", "property_identifier"):
            return code[c.start_byte : c.end_byte]
    return None


def generate_chunk_id(file_path: str, name: str | None, type: str | None) -> str:
    return hashlib.md5(f"{file_path}::{name}::{type}".encode()).hexdigest()


def is_meaningful_block(code: str):
    return code.count("\n") + 1 >= 5 and len(code) > 80


def code_parser(code: str, lang: str, file_path: str = "") -> list[dict]:
    lang = normalize_lang(lang)
    logger.info(f"🔍 Parsing file={file_path} lang={lang} size={len(code)} chars")

    chunks = ast_parse(code, lang, file_path)
    if chunks:
        logger.info(f"✅ AST success file={file_path} chunks={len(chunks)}")
        return chunks

    logger.warning(f"⚠️ AST failed → fallback used file={file_path} lang={lang}")
    chunks = fallback_split(code, lang, file_path)
    logger.info(f"🧩 Fallback chunks file={file_path} chunks={len(chunks)}")
    return chunks


def ast_parse(code: str, lang: str, file_path: str) -> list[dict]:
    try:
        parser = get_parser(lang)
    except Exception as e:
        logger.warning(f"⚠️ Parser init failed file={file_path} lang={lang} error={e}")
        return []

    try:
        tree = parser.parse(code.encode())
        root = tree.root_node
        config = RAG_BLOCKS.get(lang)

        if not config:
            logger.warning(f"⚠️ No AST config file={file_path} lang={lang}")
            return []

        target_types = (
            config.get("top_level", [])
            + config.get("methods", [])
            + config.get("expressions", [])
        )
        top_level = set(config.get("top_level", []))

        chunks, stack, nodes_checked = [], [(root, "None")], 0

        while stack:
            node, parent = stack.pop()
            nodes_checked += 1

            if node.type in target_types:
                chunk = code[node.start_byte : node.end_byte]
                if is_meaningful_block(chunk):
                    name = get_node_name(node, code)
                    block_type = BLOCK_TYPE_MAP.get(node.type, "unknown")

                    chunks.append(
                        {
                            "id": generate_chunk_id(file_path, name, block_type),
                            "type": block_type,
                            "name": name,
                            "code": chunk,
                            "file_path": file_path,
                            "language": lang,
                            "parent": parent,
                        }
                    )

                    if block_type == "class" and name:
                        parent = name  # update for children

            # propagate hierarchy
            node_name = get_node_name(node, code) if node.type in top_level else None
            next_parent = node_name or parent

            for child in node.children:
                stack.append((child, next_parent))

        logger.debug(
            f"AST stats file={file_path} nodes_checked={nodes_checked} chunks={len(chunks)}"
        )
        return chunks

    except Exception as e:
        logger.error(f"❌ AST parsing failed file={file_path} lang={lang} error={e}")
        return []


def fallback_split(
    code: str, lang: str, file_path: str, chunk_size=80, overlap=10
) -> list[dict]:
    lines = code.split("\n")
    step = chunk_size - overlap

    return [
        {
            "id": generate_chunk_id(file_path, None, "fallback"),
            "type": "fallback",
            "name": None,
            "code": "\n".join(lines[i : i + chunk_size]),
            "file_path": file_path,
            "language": lang,
            "parent": None,
        }
        for i in range(0, len(lines), step)
    ]
