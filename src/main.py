from pprint import pprint
from core.config import Config
from core.logger import get_logger
from ingestion.loader import repo_loader

logger = get_logger(__name__)
config = Config()

def main():
    repo_url = "https://github.com/xox402/data.git"

    data = repo_loader(repo_url)
    pprint(data)

if __name__ == "__main__":
    main()
