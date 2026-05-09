import os
import shutil
from pathlib import Path

import git

from src.core.logger import get_logger
from src.utils.langs import normalize_lang

MAX_FILE_SIZE_MB = 1.5  # prevent huge files

logger = get_logger(__name__)

SKIP_UPDATE = True


def repo_loader(repo_url: str) -> list[dict[str, str]]:
    destination_folder = get_username_repo(repo_url)
    path = Path(destination_folder)

    # clean clone (later replace with pull for incremental)
    if path.exists():
        if not SKIP_UPDATE:
            logger.info("🗘 Updating the code")
            shutil.rmtree(path)
            _ = git.Repo.clone_from(repo_url, path)
        else:
            logger.info(f"▶▶ Project already exist skiping the Cloning for {repo_url}")

    logger.info(f"🛠️ {repo_url} cloned to {destination_folder}")
    return read_files(path)


def get_username_repo(repo_url: str) -> str:
    clean_url = repo_url.replace(".git", "").split("/")
    username, repo = clean_url[-2], clean_url[-1]
    return f"repos/{username}/{repo}"


def read_files(root_dir: Path) -> list[dict[str, str]]:
    ignore_dirs = {".git", "node_modules", "dist", "build", "__pycache__"}

    data: list[dict[str, str]] = []

    for parent, dirnames, filenames in os.walk(root_dir):
        # filter directories in-place
        dirnames[:] = [d for d in dirnames if d not in ignore_dirs]

        for filename in filenames:
            ext = filename.split(".")[-1]

            file_path = Path(parent) / filename

            # skip large files
            if file_path.stat().st_size > MAX_FILE_SIZE_MB * 1024 * 1024:
                logger.error(f" ▶▶ Skiping the larger file: {file_path.name} ")
                continue

            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
                lang = normalize_lang(ext)

                data.append(
                    {
                        "file_path": str(file_path.relative_to(root_dir)),
                        "content": content,
                        "language": lang,
                    }
                )

            except Exception:
                # skip bad files instead of crashing pipeline
                logger.error(f"⚠️ Failed to process {file_path.name}")
                continue

    return data
