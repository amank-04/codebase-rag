from core.config import Config
from core.logger import get_logger
from ingestion.loader import repo_loader
from ingestion.parser import code_parser

logger = get_logger(__name__)
config = Config()

def main():
    repo_url = "https://github.com/xox402/data.git"

    files = repo_loader(repo_url)
    file = files[1]

    chunks = code_parser(file.get("content") or "", file.get("language") or "")

    print(f"Number of chunks: {len(chunks)}")
    print("Sample chunks:")
    for i, chunk in enumerate(chunks, 1):
        print("\n", i,"-" * 50)
        print(chunk[:150] + "..." if len(chunk) > 150 else chunk)

if __name__ == "__main__":
    main()
