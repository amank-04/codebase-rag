from core.config import Config
from core.logger import get_logger
from ingestion.embedder import encode_chunks
from ingestion.indexer import add_points_to_db, retrieve
from ingestion.loader import repo_loader
from ingestion.parser import code_parser
from utils.save_data import save_output

config = Config()
logger = get_logger(__name__)


def store_data():
    repo_url = "https://github.com/amank-04/E-Cart.git"

    files = repo_loader(repo_url)

    logger.info(f"⚙️ Parsing {len(files)} files")

    points = []
    for f in files:
        content = f.get("content") or ""
        lang = f.get("language") or ""
        file_path = f.get("file_path") or ""

        parsed = code_parser(content, lang, file_path)
        if not parsed:
            continue

        embeddings = encode_chunks(parsed)

        for chunk, embed in zip(parsed, embeddings):
            points.append(
                (
                    embed,
                    {
                        "id": chunk["id"],
                        "type": chunk["type"],
                        "name": chunk.get("name"),
                        "parent": chunk.get("parent"),
                        "file_path": file_path,
                        "lang": lang,
                        "code": chunk["code"],
                    },
                )
            )

    logger.info(f"🧩 Total Points: {len(points)}")

    logger.info("Saving to DB")
    add_points_to_db(points)
    logger.info("Data saved to DB")


def main():
    query = "how user service"

    results = retrieve(query, use_reranker=True)
    save_output(results)


if __name__ == "__main__":
    main()
