"""
Ingestion pipeline: Git/local repository loader, SHA-256 delta detection,
AST + text-fallback parsing, per-file FastEmbed vectorization, and Qdrant upsert.
"""

import hashlib
import itertools
import logging
import os
from pathlib import Path
import shutil
import uuid

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

try:
    import git
    from git.exc import GitCommandError, InvalidGitRepositoryError
    _GIT_AVAILABLE = True
except Exception:
    git = None  # type: ignore
    GitCommandError = Exception  # type: ignore
    InvalidGitRepositoryError = Exception  # type: ignore
    _GIT_AVAILABLE = False

from qdrant_client import models

from src.config import settings
from src.parsers.parser import GlobalParser
from src.search import COLLECTION_NAME, add_points_to_db, encode_dual_vectors, get_qdrant_client

logger = logging.getLogger(__name__)

SOURCE_EXTENSIONS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".java", ".kt", ".scala",
    ".go", ".rs", ".c", ".cpp", ".cc", ".h", ".hpp", ".cs",
    ".rb", ".php", ".swift", ".sql", ".sh",
}

EXCLUDED_DIRS = {
    ".git", ".github", ".gitlab", ".hg", ".svn",
    ".venv", "venv", "env", ".env", "node_modules", "bower_components", "vendor",
    "repos", "data", ".qdrant_storage",
    "dist", "build", "out", ".next", ".nuxt", ".docusaurus", ".turbo", ".vercel",
    ".angular", ".svelte-kit", "coverage", ".nyc_output", "htmlreport",
    "target", "outgenerated", ".gradle",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".eggs",
    ".vscode", ".idea", "nbproject", ".settings",
    "docs", "doc", "docs_src", "examples", "example", "translations", "locales", "i18n",
}

EXCLUDED_SUFFIXES = (".min.js", ".min.mjs", ".min.cjs", ".bundle.js", ".d.ts")

LANGUAGES_MAP = {
    "py": "python",
    "js": "javascript",
    "jsx": "javascript",
    "mjs": "javascript",
    "cjs": "javascript",
    "ts": "typescript",
    "tsx": "typescript",
    "c": "c",
    "cpp": "cpp",
    "cc": "cpp",
    "h": "c",
    "hpp": "cpp",
    "rs": "rust",
    "go": "go",
    "java": "java",
    "kt": "kotlin",
    "scala": "scala",
    "php": "php",
    "cs": "csharp",
    "rb": "ruby",
    "swift": "swift",
    "sql": "sql",
    "sh": "bash",
}


def calculate_sha256(content: str) -> str:
    """Computes a deterministic hash of UTF-8 text content."""
    return hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()


def is_local_path(target: str) -> bool:
    """Returns True if target is a local filesystem path rather than a Git URL."""
    return not target.startswith(("http://", "https://", "git@"))


def get_username_repo(target: str) -> str:
    """Generates a stable repository identifier."""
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
    """Loads source files from a remote Git repo or local directory."""
    if is_local_path(target):
        path = Path(target).resolve()
        if not path.exists() or not path.is_dir():
            raise FileNotFoundError(f"[INGEST:load] Local path does not exist: {target}")
        return read_files(path, is_git=False)

    if not _GIT_AVAILABLE:
        raise RuntimeError("[INGEST:load] GitPython / git binary is not available.")

    path = Path(get_username_repo(target))
    git_env = {"GIT_TERMINAL_PROMPT": "0"}
    if path.exists():
        try:
            repo = git.Repo(path)
        except InvalidGitRepositoryError:
            repo = None

        if settings.pull_updates and repo is not None:
            try:
                repo.git.update_environment(**git_env)
                repo.remotes.origin.fetch(kill_after_timeout=settings.git_timeout_seconds)
                repo.remotes.origin.pull(kill_after_timeout=settings.git_timeout_seconds)
            except GitCommandError:
                shutil.rmtree(path, ignore_errors=True)
                repo = None
        elif repo is None:
            shutil.rmtree(path, ignore_errors=True)

    if not path.exists():
        try:
            git.Repo.clone_from(
                target,
                path,
                env=git_env,
                kill_after_timeout=settings.git_timeout_seconds,
            )
        except GitCommandError as exc:
            raise RuntimeError(f"[INGEST:clone] Failed to clone '{target}': {exc}") from exc

    return read_files(path, is_git=True)


def read_files(root_dir: Path, is_git: bool = True) -> list[dict[str, str]]:
    """Crawls source files using git ls-files or filesystem rglob."""
    data: list[dict[str, str]] = []
    max_bytes = settings.max_file_size_mb * 1024 * 1024

    if is_git and _GIT_AVAILABLE:
        try:
            repo = git.Repo(root_dir)
            file_list = [root_dir / f for f in repo.git.ls_files().splitlines() if f]
        except Exception:
            file_list = list(root_dir.rglob("*"))
    else:
        file_list = list(root_dir.rglob("*"))

    for file_path in file_list:
        if not file_path.is_file():
            continue

        try:
            rel_path = file_path.relative_to(root_dir)
            relative_str = str(rel_path)
            dir_parts = set(rel_path.parts[:-1])
        except ValueError:
            relative_str = str(file_path)
            dir_parts = set(file_path.parent.parts)

        if (dir_parts & EXCLUDED_DIRS) or any(d.endswith(".egg-info") for d in dir_parts):
            continue

        name_lower = file_path.name.lower()
        ext = file_path.suffix.lower()
        if (
            ext not in SOURCE_EXTENSIONS
            or name_lower.endswith(EXCLUDED_SUFFIXES)
            or file_path.stat().st_size > max_bytes
        ):
            continue

        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:
            raise RuntimeError(f"[INGEST:read] Failed reading '{relative_str}': {exc}") from exc

        if "\x00" in content:
            continue

        clean_ext = ext.lstrip(".")
        data.append({
            "file_path": relative_str,
            "content": content,
            "language": LANGUAGES_MAP.get(clean_ext, clean_ext),
            "sha256": calculate_sha256(content),
        })

    return data


def get_indexed_file_states(repo_name: str, collection_name: str = COLLECTION_NAME) -> dict[str, str]:
    """Retrieves {file_path: sha256} for all indexed chunks of repo."""
    c = get_qdrant_client()
    target_col = collection_name
    if not c.collection_exists(target_col):
        return {}

    file_hashes: dict[str, str] = {}
    offset = None

    while True:
        try:
            records, offset = c.scroll(
                collection_name=target_col,
                scroll_filter=models.Filter(
                    must=[models.FieldCondition(key="repo_name", match=models.MatchValue(value=repo_name))]
                ),
                limit=100,
                with_payload=["file_path", "metadata"],
                offset=offset,
            )
        except Exception as exc:
            raise RuntimeError(f"[INGEST:delta] Qdrant scroll failed for '{repo_name}': {exc}") from exc

        for record in records:
            payload = record.payload or {}
            f_path = payload.get("file_path")
            sha = payload.get("metadata", {}).get("sha256", "")
            if f_path and sha:
                file_hashes[f_path] = sha

        if offset is None:
            break

    return file_hashes


def compute_delta(
    repo_name: str,
    incoming_files: list[dict],
    collection_name: str = COLLECTION_NAME,
    existing_states: dict[str, str] | None = None,
) -> tuple[list[dict], list[str]]:
    """Compares incoming file hashes against existing indexed state."""
    existing = (
        existing_states
        if existing_states is not None
        else get_indexed_file_states(repo_name, collection_name)
    )
    to_process: list[dict] = []
    to_purge: list[str] = []
    incoming_paths: set[str] = set()

    for file_info in incoming_files:
        path = file_info["file_path"]
        incoming_paths.add(path)
        if path not in existing:
            to_process.append(file_info)
        elif existing[path] != file_info["sha256"]:
            to_purge.append(path)
            to_process.append(file_info)

    for path in existing:
        if path not in incoming_paths:
            to_purge.append(path)

    return to_process, to_purge


def purge_file_vectors(
    repo_name: str, file_paths: list[str], collection_name: str = COLLECTION_NAME
) -> None:
    """Deletes vectors for given file paths."""
    if not file_paths:
        return
    c = get_qdrant_client()
    target_col = collection_name
    if not c.collection_exists(target_col):
        return

    try:
        c.delete(
            collection_name=target_col,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(key="repo_name", match=models.MatchValue(value=repo_name)),
                    models.Filter(
                        should=[
                            models.FieldCondition(key="file_path", match=models.MatchValue(value=p))
                            for p in file_paths
                        ]
                    ),
                ]
            ),
        )
    except Exception as exc:
        raise RuntimeError(f"[INGEST:purge] Failed deleting stale vectors: {exc}") from exc


def _chunked_iterable(iterable, size: int):
    it = iter(iterable)
    while batch := list(itertools.islice(it, size)):
        yield batch


def ingest(target: str, collection_name: str = COLLECTION_NAME) -> tuple[str, int]:
    """Ingests a repository sequentially with per-file embedding progress.

    Returns (repo_name, total_chunks_built).
    """
    repo_name = get_username_repo(target)
    files = repo_loader(target)
    if not files:
        raise RuntimeError(f"[INGEST:load] No source files found in '{target}'.")

    to_process, to_purge = compute_delta(repo_name, files, collection_name)
    incoming_paths = {f["file_path"] for f in files}
    deleted_paths = [p for p in to_purge if p not in incoming_paths]
    print(
        f"  Repo: {repo_name} | Scanned: {len(files)} file(s) | "
        f"Changed/New: {len(to_process)} | Changed: {len(to_purge) - len(deleted_paths)} | "
        f"Deleted: {len(deleted_paths)}",
        flush=True,
    )

    if deleted_paths:
        purge_file_vectors(repo_name, deleted_paths, collection_name)

    if not to_process:
        print("  Up to date — no files need re-embedding.", flush=True)
        return repo_name, 0

    parser = GlobalParser()
    total_chunks = 0

    for idx, f in enumerate(to_process, 1):
        file_path = f["file_path"]
        try:
            parsed = parser.parse_file(file_path, f["content"])
        except Exception as exc:
            raise RuntimeError(f"[INGEST:parse] '{file_path}': {exc}") from exc

        if not parsed:
            print(f"  [{idx}/{len(to_process)}] {file_path} -> 0 chunks (skipped)", flush=True)
            continue

        chunk_dicts = [
            {
                "chunk_id": str(
                    uuid.uuid5(uuid.NAMESPACE_DNS, f"{repo_name}|{c.chunk_id}")
                ),
                "file_path": c.file_path,
                "language": c.language,
                "code_type": c.code_type,
                "name": c.name,
                "parent": c.parent,
                "code": c.code,
                "metadata": {**c.metadata, "sha256": f["sha256"]},
            }
            for c in parsed
        ]

        file_points: list[tuple] = []
        for batch in _chunked_iterable(chunk_dicts, settings.embed_batch_size):
            try:
                embeddings = encode_dual_vectors(batch)
            except Exception as exc:
                raise RuntimeError(f"[INGEST:embed] '{file_path}': {exc}") from exc

            for chunk, embed in zip(batch, embeddings):
                file_points.append((
                    embed["dense_vector"],
                    embed["sparse_vector"],
                    {
                        "id": chunk["chunk_id"],
                        "code_type": chunk["code_type"],
                        "name": chunk["name"],
                        "parent": chunk["parent"],
                        "file_path": chunk["file_path"],
                        "lang": chunk["language"],
                        "code": chunk["code"],
                        "metadata": chunk["metadata"],
                        "repo_name": repo_name,
                    },
                ))

        purge_file_vectors(repo_name, [file_path], collection_name)
        try:
            add_points_to_db(file_points, collection_name=collection_name)
        except Exception:
            purge_file_vectors(repo_name, [file_path], collection_name)
            raise
        total_chunks += len(chunk_dicts)
        print(f"  [{idx}/{len(to_process)}] {file_path} -> {len(chunk_dicts)} chunk(s) (total: {total_chunks})", flush=True)

    return repo_name, total_chunks
