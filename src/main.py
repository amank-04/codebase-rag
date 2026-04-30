from core.config import Config
from core.logger import get_logger

logger = get_logger(__name__)
config = Config()

def main():
    logger.info(config)

if __name__ == "__main__":
    main()
