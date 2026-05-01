from pathlib import Path
import shutil
import git

def repo_loader(repo_url: str) -> list[dict[str, str]]:
    destination_folder = get_username_repo(repo_url)
    path = Path(destination_folder)

    data: list[dict[str, str]] = []

    if path.exists():
        shutil.rmtree(destination_folder)

    _ = git.Repo.clone_from(repo_url, destination_folder)

    data = read_files(destination_folder)

    return data

def get_username_repo(repo_url: str) -> str:
    clean_url = repo_url.replace(".git", "").split("/")
    username, repo = clean_url[-2], clean_url[-1]

    return f"repos/{username}/{repo}"

def read_files(root_dir: str)-> list[dict[str, str]]:
    ignore_files = set([".git", ".gitignore", "node_modules", "dist", "build"])
    supported_files = set(["py", "js", "ts", "go", "java", "cpp", "sql", "ru"])
    root_path = Path(root_dir)

    data: list[dict[str, str]] = []

    for parent, dirnames, filenames in root_path.walk():
        dirnames[:] = ([d for d in dirnames if d not in ignore_files])

        for filename in filenames:
            if filename.split(".")[-1] in supported_files:
                file_path = parent / filename
                try:
                    content = file_path.read_text(encoding="utf-8", errors="ignore")
                    lang = get_language(file_path.suffix[1:])

                    data.append({
                        "file_path": file_path.relative_to(Path()).__str__(),
                        "content": content,
                        "language": lang,
                    })
                except Exception as e:
                    raise e
    return data

def get_language(type: str) -> str:
    types_map = {
            "py": "python", "cpp": "c++", "go": "go",
            "ts": "typescript", "js": "javascript",
            "java": "java", "ru": "rust"
    }

    if type in types_map:
        return types_map[type]

    return type
