UNIVERSAL_IGNORE_EXTS = {
    # Media & Assets 
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico", ".tiff", ".bmp",
    ".mp4", ".webm", ".avi", ".mov", ".flv", ".mkv", ".wmv",
    ".mp3", ".wav", ".flac", ".ogg", ".aac", ".m4a",
    
    # Documents & Compressed Archives
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".zip", ".tar", ".gz", ".rar", ".7z", ".bz2", ".xz", ".tgz",
    
    # Fonts & Visual Resources
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    
    # Compiled Code, Binaries & Machine Artifacts
    ".pyc", ".pyd", ".pyo", ".so", ".dll", ".exe", ".bin", ".class", ".jar", ".war",
    ".db", ".sqlite", ".sqlite3", ".pckl", ".pickle", ".npy", ".npz",
    ".DS_Store", "Thumbs.db"
}

EXCLUDED_DIRS = {
    # General Version Control & Environments
    ".git", ".github", ".gitlab", ".hg", ".svn",
    ".venv", "venv", "env", ".env", "node_modules", "bower_components",
    
    # Frontend Build, SSR & Cache Artifacts (React, Next.js, Angular, Remix, Vite)
    "dist", "build", "out", ".next", ".nuxt", ".docusaurus", ".turbo", ".vercel", 
    ".angular", ".svelte-kit", "coverage", ".nyc_output", "htmlreport",
    
    # Backend Build & Package Compilation Artifacts (Spring Boot, Java, Python)
    "target", "outgenerated", ".gradle", "build/libs", "build/classes",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", 
    "poetry.lock", "pip-wheel-metadata", ".eggs", "*.egg-info",
    
    # IDE & Workspace Environments
    ".vscode", ".idea", "nbproject", "projectfiles", ".settings"
}

EXCLUDED_FILES = {
    # System & Environment Files
    ".env", ".env.local", ".env.development", ".env.production", ".env.example",
    "DS_Store", ".DS_Store",
    
    # Dependency Lockfiles
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "bun.lock",
    "poetry.lock", "Pipfile.lock", "Cargo.lock", "go.sum",
    
    # Common Linters, Formatters, & Meta-configs
    ".editorconfig", ".prettierrc", ".prettierignore", ".eslintrc", ".eslintignore",
    ".gitignore", ".gitattributes", ".gitkeep", ".gitmodules", 
    "tsconfig.tsbuildinfo", "jsconfig.json"
}
