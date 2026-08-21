#!/usr/bin/env python3
"""
Собирает код проекта в один текстовый файл.

По умолчанию берёт только папку `src/` внутри указанного проекта (это и есть
исходный код — тесты, конфиги, venv и прочее туда не входят). Пропускает
служебные директории (venv, .git, кэши и т.п.) и бинарные/слишком большие
файлы, и записывает содержимое каждого оставшегося файла в один .txt с
заголовками-разделителями и путём относительно папки src.

Использование:
    python3 collect_code.py [путь_к_проекту] [выходной_файл]

Примеры:
    python3 collect_code.py
        # берёт ./src из текущей папки, пишет в project_export.txt

    python3 collect_code.py ~/projects/30389-solution
        # берёт ~/projects/30389-solution/src

    python3 collect_code.py ~/projects/30389-solution export.txt

Дополнительные флаги:
    --subdir src            # какую подпапку внутри проекта брать (по умолчанию "src")
    --whole-project          # взять весь проект целиком, а не только --subdir
    --ext .py,.js,.md       # ограничить набор расширений (через запятую)
    --max-size 500000       # пропускать файлы крупнее N байт (по умолчанию 500 КБ)
    --include-hidden        # не пропускать скрытые файлы/папки (кроме служебных)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Папки, которые никогда не нужно включать в выгрузку.
EXCLUDE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".idea",
    ".vscode",
    "dist",
    "build",
    ".next",
    ".cache",
    "coverage",
    ".tox",
    "site-packages",
}

# Расширения, которые считаем кодом/текстом по умолчанию.
DEFAULT_EXTENSIONS = {
    ".py", ".pyi",
    ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".java", ".kt", ".go", ".rs", ".c", ".h", ".cpp", ".hpp", ".cs",
    ".rb", ".php", ".swift",
    ".html", ".css", ".scss", ".sass",
    ".sql",
    ".sh", ".bash", ".ps1",
    ".yml", ".yaml", ".json", ".toml", ".cfg", ".ini", ".env.example",
    ".md", ".txt", ".rst",
}

# Файлы без расширения, которые тоже стоит включать, если попадутся.
KNOWN_NAMES_WITHOUT_EXTENSION = {
    "Dockerfile",
    "Makefile",
    "Procfile",
    ".gitignore",
    ".dockerignore",
    ".env.example",
}

DEFAULT_MAX_SIZE = 500_000  # байт


def is_probably_binary(path: Path, sample_size: int = 2048) -> bool:
    """Грубая проверка на бинарный файл: наличие нулевого байта в начале."""
    try:
        with path.open("rb") as f:
            chunk = f.read(sample_size)
    except OSError:
        return True
    return b"\x00" in chunk


def should_include_file(
    path: Path,
    extensions: set[str] | None,
    max_size: int,
) -> bool:
    if path.name in KNOWN_NAMES_WITHOUT_EXTENSION:
        pass
    elif extensions is not None and path.suffix.lower() not in extensions:
        return False
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size == 0 or size > max_size:
        return False
    if is_probably_binary(path):
        return False
    return True


def iter_project_files(
    root: Path,
    extensions: set[str] | None,
    max_size: int,
    include_hidden: bool,
):
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in EXCLUDE_DIRS for part in rel_parts[:-1]):
            continue
        if not include_hidden and any(
            part.startswith(".") and part not in KNOWN_NAMES_WITHOUT_EXTENSION
            for part in rel_parts
        ):
            continue
        if should_include_file(path, extensions, max_size):
            yield path


def collect(
    root: Path,
    output: Path,
    extensions: set[str] | None,
    max_size: int,
    include_hidden: bool,
) -> None:
    files = list(iter_project_files(root, extensions, max_size, include_hidden))

    with output.open("w", encoding="utf-8") as out:
        out.write(f"# Экспорт проекта: {root}\n")
        out.write(f"# Всего файлов: {len(files)}\n\n")
        out.write("# Оглавление\n")
        for path in files:
            rel = path.relative_to(root)
            out.write(f"#   {rel}\n")
        out.write("\n")

        for path in files:
            rel = path.relative_to(root)
            out.write("=" * 80 + "\n")
            out.write(f"FILE: {rel}\n")
            out.write("=" * 80 + "\n")
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                out.write(f"[не удалось прочитать файл: {exc}]\n\n")
                continue
            out.write(content)
            if not content.endswith("\n"):
                out.write("\n")
            out.write("\n")

    total_bytes = sum(p.stat().st_size for p in files)
    print(f"Готово: {len(files)} файлов, {total_bytes / 1024:.1f} КБ исходного кода.")
    print(f"Результат записан в: {output}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", default=".", help="Путь к папке проекта (по умолчанию текущая)")
    parser.add_argument("output", nargs="?", default="project_export.txt", help="Путь к выходному файлу")
    parser.add_argument("--subdir", default="src", help="Подпапка проекта для сбора кода (по умолчанию 'src')")
    parser.add_argument(
        "--whole-project",
        action="store_true",
        help="Собрать весь проект целиком, игнорируя --subdir",
    )
    parser.add_argument("--ext", default=None, help="Список расширений через запятую, например .py,.js,.md")
    parser.add_argument("--max-size", type=int, default=DEFAULT_MAX_SIZE, help="Максимальный размер файла в байтах")
    parser.add_argument("--include-hidden", action="store_true", help="Включать скрытые файлы/папки")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    project_root = Path(args.root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()

    if not project_root.is_dir():
        print(f"Ошибка: папка не найдена: {project_root}", file=sys.stderr)
        return 1

    if args.whole_project:
        scan_root = project_root
    else:
        scan_root = project_root / args.subdir
        if not scan_root.is_dir():
            print(
                f"Ошибка: подпапка '{args.subdir}' не найдена в {project_root}.\n"
                f"Используй --whole-project, чтобы собрать весь проект, "
                f"или --subdir <имя>, чтобы указать другую подпапку.",
                file=sys.stderr,
            )
            return 1

    extensions = None
    if args.ext:
        extensions = {e if e.startswith(".") else f".{e}" for e in args.ext.split(",")}

    collect(scan_root, output, extensions, args.max_size, args.include_hidden)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
    