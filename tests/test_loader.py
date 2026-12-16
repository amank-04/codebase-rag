"""Unit tests for the file loader utility functions."""

from pathlib import Path
import pytest

from src.ingest import calculate_sha256, get_username_repo, is_local_path, read_files


class TestIsLocalPath:
    def test_http_is_remote(self):
        assert not is_local_path("https://github.com/user/repo.git")

    def test_git_ssh_is_remote(self):
        assert not is_local_path("git@github.com:user/repo.git")

    def test_absolute_path_is_local(self):
        assert is_local_path("/home/user/projects/myapp")

    def test_relative_path_is_local(self):
        assert is_local_path("./my-project")


class TestGetUsernameRepo:
    def test_github_https_url(self):
        result = get_username_repo("https://github.com/fastapi/fastapi.git")
        assert result == "repos/fastapi/fastapi"

    def test_github_https_no_dot_git(self):
        result = get_username_repo("https://github.com/user/repo")
        assert result == "repos/user/repo"

    def test_local_path(self):
        result = get_username_repo("/home/user/projects/my-app")
        assert result == "local/my-app"

    def test_ssh_url(self):
        result = get_username_repo("git@github.com:octocat/hello-world.git")
        assert result == "repos/octocat/hello-world"


class TestCalculateSha256:
    def test_deterministic(self):
        content = "def hello(): pass"
        assert calculate_sha256(content) == calculate_sha256(content)

    def test_different_content_different_hash(self):
        assert calculate_sha256("aaa") != calculate_sha256("bbb")

    def test_empty_string(self):
        result = calculate_sha256("")
        assert len(result) == 64  # SHA-256 hex string


class TestReadFiles:
    def test_read_files_inside_repos_folder(self, tmp_path):
        """Files inside a root_dir that happens to be named 'repos' must NOT be excluded."""
        repos_dir = tmp_path / "repos" / "owner" / "myrepo"
        src_dir = repos_dir / "src"
        src_dir.mkdir(parents=True)
        py_file = src_dir / "app.py"
        py_file.write_text("print('hello')")

        files = read_files(repos_dir, is_git=False)
        assert len(files) == 1
        assert files[0]["file_path"] == "src/app.py"

    def test_excluded_subdirs_are_ignored(self, tmp_path):
        """Non-source dirs (venv, docs, build, egg-info) and non-code/generated files are skipped."""
        root = tmp_path / "project"
        root.mkdir()
        (root / "valid.py").write_text("a = 1")
        (root / "README.md").write_text("# docs")
        (root / "package-lock.json").write_text("{}")
        (root / "app.min.js").write_text("var x=1;")
        (root / "types.d.ts").write_text("declare const x: number;")
        (root / "LICENSE").write_text("MIT")

        for ignored_dir in (".venv", "docs", "docs_src", "examples", "dist", "pkg.egg-info"):
            d = root / ignored_dir
            d.mkdir()
            (d / "ignored.py").write_text("b = 2")

        tests_dir = root / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_valid.py").write_text("assert True")

        files = read_files(root, is_git=False)
        paths = sorted(f["file_path"] for f in files)
        assert paths == ["tests/test_valid.py", "valid.py"]
