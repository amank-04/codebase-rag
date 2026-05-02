from core.config import Config
from core.logger import get_logger
from ingestion.embedder import encoder
from ingestion.loader import repo_loader
from ingestion.parser import code_parser

config = Config()


def main():
    logger = get_logger(__name__)
    repo_url = "https://github.com/xox402/code-examples.git"

    files = repo_loader(repo_url)

    all_chunks: list[str] = []
    logger.info(f"⚙️ Parsing {len(files)} files")
    for f in files:
        content = f.get("content") or ""
        lang = f.get("language") or ""
        file_path = f.get("file_path") or ""

        parsed = code_parser(content, lang, file_path)
        all_chunks.extend(parsed)
        break

    logger.info(f"🧩 Total chunks: {len(all_chunks)}")
    embeds = [encoder(c) for c in all_chunks]
    logger.info(f"📐 Embedding shape: {len(embeds)}")
    logger.info(f"1st chunk: {len(embeds[0])}")


if __name__ == "__main__":
    main()
