import hashlib
import logging
import shutil
import uuid
from pathlib import Path

import git
from git.exc import GitCommandError, InvalidGitRepositoryError

from src.utils.loader_helper import EXCLUDED_DIRS, EXCLUDED_FILES, UNIVERSAL_IGNORE_EXTS

MAX_FILE_SIZE_MB = 1.5
PULL_UPDATES = False

logger = logging.getLogger(__name__)

LANGUAGES_MAP = {
    "py": "python",
    "js": "javascript",
    "jsx": "javascript",
    "ts": "typescript",
    "tsx": "typescript",
    "cpp": "cpp",
    "rs": "rust",
    "go": "go",
    "java": "java",
    "php": "php",
    "cs": "csharp",
}


def calculate_sha256(content: str) -> str:
    """Computes a deterministic hash of file text content."""
    return hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()


def is_local_path(target: str) -> bool:
    return not target.startswith(("http://", "https://", "git@"))


def get_username_repo(target: str) -> str:
    """Generates a unique identifier from a git URL or local path."""
    if is_local_path(target):
        return f"local/{Path(target).resolve().name}"

    clean_url = target.rstrip("/")
    if clean_url.endswith(".git"):
        clean_url = clean_url[:-4]

    if ":" in clean_url and not clean_url.startswith("http"):
        clean_url = clean_url.split(":")[-1]

    parts = clean_url.split("/")
    if len(parts) >= 2:
        return f"repos/{parts[-2]}/{parts[-1]}"

    return f"repos/unknown_user/repo-{str(uuid.uuid4())[:8]}"


def repo_loader(target: str) -> list[dict[str, str]]:
    """Loads files from a remote git URL or local directory."""
    if is_local_path(target):
        path = Path(target).resolve()
        if not path.exists() or not path.is_dir():
            logger.error(f"Local path does not exist or is not a directory: {target}")
            return []
        logger.info(f"Processing local directory: {path}")
        return read_files(path, is_git=False)

    destination_folder = get_username_repo(target)
    path = Path(destination_folder)

    if path.exists():
        if PULL_UPDATES:
            logger.info(f"Checking for updates: {target}")
            try:
                repo = git.Repo(path)
                repo.remotes.origin.fetch()
                repo.remotes.origin.pull()
                logger.info("Repository is up to date")
            except (InvalidGitRepositoryError, GitCommandError) as e:
                logger.warning(f"Git error, re-cloning: {e}")
                shutil.rmtree(path, ignore_errors=True)
                git.Repo.clone_from(target, path)
        else:
            logger.info(f"Using cached clone for {target}")
    else:
        logger.info(f"Cloning {target} to {destination_folder}")
        try:
            git.Repo.clone_from(target, path, env={"GIT_TERMINAL_PROMPT": "0"})
        except GitCommandError as e:
            logger.error(f"Failed to clone repository: {e}")
            return []

    return read_files(path, is_git=True)


def read_files(root_dir: Path, is_git: bool = True) -> list[dict[str, str]]:
    """Crawls code files using git index (if available) or filesystem walk."""
    data: list[dict[str, str]] = []

    if is_git:
        try:
            repo = git.Repo(root_dir)
            file_list = [root_dir / f for f in repo.git.ls_files().splitlines() if f]
        except InvalidGitRepositoryError:
            logger.warning(f"Not a valid git repo at {root_dir}, falling back to filesystem walk")
            is_git = False

    if not is_git:
        file_list = list(root_dir.rglob("*"))

    for file_path in file_list:
        if not file_path.is_file():
            continue

        try:
            relative_str = str(file_path.relative_to(root_dir))
        except ValueError:
            relative_str = str(file_path)

        path_parts = set(file_path.parts)
        if (path_parts & EXCLUDED_DIRS) or (file_path.name in EXCLUDED_FILES):
            continue

        ext = file_path.suffix.lower()
        if ext in UNIVERSAL_IGNORE_EXTS:
            continue

        if file_path.stat().st_size > MAX_FILE_SIZE_MB * 1024 * 1024:
            logger.warning(f"Skipping large file: {relative_str}")
            continue

        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")

            if "\x00" in content:
                continue

            clean_ext = ext.lstrip(".")
            data.append({
                "file_path": relative_str,
                "content": content,
                "language": LANGUAGES_MAP.get(clean_ext, clean_ext),
                "sha256": calculate_sha256(content),
            })
        except Exception as e:
            logger.error(f"Failed to process {relative_str}: {e}")

    logger.info(f"Read {len(data)} files for ingestion")
    return data
