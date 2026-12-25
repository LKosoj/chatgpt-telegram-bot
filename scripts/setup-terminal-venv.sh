#!/bin/sh
# Окружение Python для терминала: sh scripts/setup-terminal-venv.sh [каталог]
# Запускать от пользователя службы бота: иначе он не сможет ставить туда пакеты.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
DIR=${1:-"$ROOT/.venv-terminal"}
# --seed кладёт pip в окружение, без него `pip install` ушёл бы в системный
uv venv --seed --allow-existing --python 3.12 "$DIR"
uv pip install --python "$DIR/bin/python" -r "$ROOT/requirements-terminal.txt"
"$DIR/bin/python" -c "import pandas, numpy, openpyxl, xlsxwriter, xlrd, tabulate, docx, pptx, defusedxml, pypdf, pdfplumber, reportlab, pdf2image, PIL, matplotlib, bs4, lxml, html2text, requests"
# относительный путь в TERMINAL_VENV считается от корня репозитория, поэтому печатаем полный
printf 'TERMINAL_VENV=%s\n' "$(CDPATH= cd -- "$DIR" && pwd)"
