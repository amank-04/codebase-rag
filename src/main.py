from core.config import Config
from core.logger import get_logger
from ingestion.embedder import encoder
from ingestion.loader import repo_loader
from ingestion.parser import code_parser

config = Config()


def main():
    logger = get_logger(__name__)
    repo_url = "https://github.com/srctips/polyglot.git"

    files = repo_loader(repo_url)

    all_chunks: list[str] = []
    logger.info(f"⚙️ Parsing {len(files)} files")
    for f in files:
        content = f.get("content") or ""
        lang = f.get("language") or ""

        parsed = code_parser(content, lang)
        all_chunks.extend(parsed)

    logger.info(f"🧩 Total chunks: {len(all_chunks)}")

    embeds = encoder(all_chunks)

    logger.info(f"📐 Embedding shape: {len(embeds)}")


if __name__ == "__main__":
    main()
