from src.ingestion.loader import repo_loader


def main():
    repo_url = "https://github.com/amank-04/E-Cart.git"
    files = repo_loader(repo_url)
    print([file.get("file_path") for file in files])


if __name__ == "__main__":
    main()
