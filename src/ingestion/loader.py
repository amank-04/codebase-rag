import shutil
import uuid
from pathlib import Path

import git
from git.exc import GitCommandError, InvalidGitRepositoryError

from src.core.logger import get_logger

MAX_FILE_SIZE_MB = 1.5
PULL_UPDATES: bool = False  # enable the pull logic

logger = get_logger(__name__)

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

UNIVERSAL_IGNORE_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",  # images
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".rar",  # files
    ".mp4",
    ".webm",
    ".mp3",
    ".wav",  # videos
    ".ttf",
    ".otf",
    ".woff",
    ".woff2",
    ".eot",  # other formats
    ".pyc",
    ".pyd",
    ".so",
    ".dll",
    ".exe",
    ".bin",  # binaries
}

EXCLUDED_DIRS = {
    "dist",
    "build",
    "node_modules",
    "__pycache__",
    ".next",
    "outgenerated",
    "coverage",
}

EXCLUDED_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "bun.lock",
    ".editorconfig",
    ".prettierrc",
    ".gitignore",
    ".gitkeep",
}


def repo_loader(repo_url: str) -> list[dict[str, str]]:
    destination_folder = get_username_repo(repo_url)
    path = Path(destination_folder)

    if path.exists():
        if PULL_UPDATES:
            logger.info(f"🗘 Checking for updates: {repo_url}")
            try:
                repo = git.Repo(path)
                origin = repo.remotes.origin

                # fetch and pull latest changes
                origin.fetch()
                origin.pull()
                logger.info("✅ Repository is up to date.")

            except (InvalidGitRepositoryError, GitCommandError) as e:
                logger.warning(
                    f"⚠️ Git error on existing folder. Wiping and re-cloning... ({e})"
                )
                shutil.rmtree(path, ignore_errors=True)
                git.Repo.clone_from(repo_url, path)
        else:
            logger.info(f"▶▶ Skipping update for {repo_url}")
    else:
        logger.info(f"🛠️ Cloning {repo_url} to {destination_folder}")
        try:
            git.Repo.clone_from(repo_url, path, env={"GIT_TERMINAL_PROMPT": "0"})
        except GitCommandError as e:
            logger.error(f"❌ Failed to clone repository: {e}")
            return []

    return read_files(path)


def get_username_repo(repo_url: str) -> str:
    """
    Git repo URL parsing. Handles trailing slashes, .git extensions,
    and SSH formats (git@github.com:user/repo.git)
    """
    clean_url = repo_url.rstrip("/")
    if clean_url.endswith(".git"):
        clean_url = clean_url[:-4]

    # handle SSH format
    if ":" in clean_url and not clean_url.startswith("http"):
        clean_url = clean_url.split(":")[-1]

    parts = clean_url.split("/")
    if len(parts) >= 2:
        username, repo = parts[-2], parts[-1]
        return f"repos/{username}/{repo}"

    # fallback
    return f"repos/unknown_user/repo-{str(uuid.uuid4())[:8]}"


def read_files(root_dir: Path) -> list[dict[str, str]]:
    data: list[dict[str, str]] = []

    try:
        repo = git.Repo(root_dir)
        tracked_files = repo.git.ls_files().splitlines()
    except InvalidGitRepositoryError:
        logger.error(f"❌ Cannot read files: Not a valid git repository at {root_dir}")
        return []

    for file_str in tracked_files:
        if not file_str:
            continue

        file_path = root_dir / file_str

        if set(file_path.parts) & EXCLUDED_DIRS:
            continue

        if file_path.name in EXCLUDED_FILES:
            continue

        # file was tracked but deleted locally before commit
        if not file_path.exists() or not file_path.is_file():
            continue

        ext = file_path.suffix.lower()

        # ignored binary/media files
        if ext in UNIVERSAL_IGNORE_EXTS:
            continue

        # skip large files
        if file_path.stat().st_size > MAX_FILE_SIZE_MB * 1024 * 1024:
            logger.warning(f"⏩ Skipping large file: {file_str}")
            continue

        try:
            # unknown file encodings
            content = file_path.read_text(encoding="utf-8", errors="ignore")

            # ignore binary file
            if "\x00" in content:
                logger.warning(f"⏩ Skipping apparent binary file: {file_str}")
                continue

            ext = ext.lstrip(".")
            lang = LANGUAGES_MAP.get(ext, ext)

            data.append(
                {
                    "file_path": file_str,
                    "content": content,
                    "language": lang,
                }
            )

        except Exception as e:
            logger.error(f"⚠️ Failed to process {file_str}: {e}")
            continue

    logger.info(f"✅ Successfully read {len(data)} valid files for RAG ingestion.")
    return data
