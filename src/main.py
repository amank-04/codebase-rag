from core.config import Settings
from core.logger import get_logger

logger = get_logger(__name__)
config = Settings()

def main():
    logger.info(config)

if __name__ == "__main__":
    main()
