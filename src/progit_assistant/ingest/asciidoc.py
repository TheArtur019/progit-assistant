"""Парсер AsciiDoc-исходников книги Pro Git (этап M1.2).

Разбирает раскрытый документ (см. :mod:`loader`) на разделы:

* заголовки ``=``…``======`` с якорями ``[[id]]`` / ``[#id]``;
* путь «глава → раздел → подраздел»;
* стабильный ``section_id`` вида ``<глава>#<якорь-или-slug>``
  (для корневого заголовка главы — ``<глава>``);
* очистку инлайн-разметки (``*bold*``, ``_italic_``, ```code```, ``<<xref>>``,
  ссылки ``url[text]``, терм-индексы ``(((…)))`` и т.п.);
* сохранение текста код-блоков (``----``), плоский текст таблиц (``|===``),
  удаление служебных атрибутов, изображений и директив.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from progit_assistant.ingest.loader import Document, load_documents

__all__ = ["Section", "parse_corpus", "parse_document", "slugify", "clean_inline"]

# --- Регулярные выражения разметки -----------------------------------------

_HEADING_RE = re.compile(r"^(={1,6})\s+(.+?)\s*$")
_ANCHOR_BRACKET_RE = re.compile(r"^\[\[([^\]]+)\]\]$")
_ANCHOR_HASH_RE = re.compile(r"^\[#([A-Za-z0-9_.:-]+)\]$")
_ATTR_LINE_RE = re.compile(r"^\[[^\n]*\]$")
_ATTR_ENTRY_RE = re.compile(r"^:[A-Za-z0-9_-]+:(?:\s.*)?$")
_CONDITIONAL_RE = re.compile(r"^(?:ifdef|ifndef|endif|ifeval)::")
_BLOCK_TITLE_RE = re.compile(r"^\.[^\s.]")
_LIST_ITEM_RE = re.compile(r"^\s*(\*+|\.+|-|\d+\.)\s+(.*)$")
_LISTING_DELIM_RE = re.compile(r"^-{4,}$")
_EXAMPLE_DELIM_RE = re.compile(r"^={4,}$")
_TABLE_DELIM_RE = re.compile(r"^\|={3,}$")
_IMAGE_BLOCK_RE = re.compile(r"^image::")
_IMAGE_ALT_RE = re.compile(r"^image::[^\[]*\[(.*)\]\s*$")

_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_INLINE_IMAGE_RE = re.compile(r"(?<![A-Za-z0-9_])image:[^\s\[\]]+\[[^\]]*\]")
_LINK_MACRO_RE = re.compile(r"link:([^\s\[\]<>]+)\[([^\]]*)\]")
_URL_RE = re.compile(r"(https?://[^\s\[\]<>]+)\[([^\]]*)\]")
_XREF_RE = re.compile(r"<<([^<>\n]+?)>>")
_INDEX_TERM_RE = re.compile(r"\(\(\(.*?\)\)\)")
_STRONG_RE = re.compile(r"\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*")
_EM_RE = re.compile(r"__(?!\s)([^_\n]+?)(?<!\s)__")
_BOLD_RE = re.compile(r"\*(?!\s)([^*\n]+?)(?<!\s)\*")
_ITALIC_RE = re.compile(r"(?<![\w])_(?!\s)([^_\n]+?)(?<!\s)_(?![\w])")
_PLUS_RE = re.compile(r"(?<![\w+])\+(?=\S)([^+\n]+?)(?<=\S)\+(?![\w+])")
_SUP_RE = re.compile(r"\^(\S+?)\^")
_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]<>+#])")
_PLACEHOLDER_RE = re.compile(r"\x00(\d+)\x00")
_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")


@dataclass(frozen=True)
class Section:
    """Раздел книги: заголовок и очищенный текст до следующего заголовка."""

    section_id: str
    doc_id: str
    title: str
    level: int
    anchor: str | None
    path: tuple[str, ...]
    source_file: str
    text: str


@dataclass
class _Draft:
    section_id: str
    doc_id: str
    title: str
    level: int
    anchor: str | None
    path: tuple[str, ...]
    source_file: str
    blocks: list[str] = field(default_factory=list)


def slugify(text: str) -> str:
    """Сделать стабильный slug из заголовка (кириллица сохраняется)."""
    lowered = text.lower().strip()
    slug = re.sub(r"[\W_]+", "-", lowered, flags=re.UNICODE)
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    return slug or "section"


def clean_inline(text: str, xref_labels: Mapping[str, str] | None = None) -> str:
    """Убрать инлайн-разметку AsciiDoc, сохранив читаемый текст.

    ``xref_labels`` задаёт соответствие «цель ссылки → её заголовок»;
    перекрёстные ссылки без явной подписи (``<<target>>``) заменяются
    названием раздела, а неизвестные цели опускаются.
    """
    code_spans: list[str] = []

    def stash_code(match: re.Match[str]) -> str:
        code_spans.append(match.group(1))
        return f"\x00{len(code_spans) - 1}\x00"

    result = _CODE_SPAN_RE.sub(stash_code, text)
    result = _INLINE_IMAGE_RE.sub("", result)

    def replace_link(match: re.Match[str]) -> str:
        target = match.group(1)
        label = match.group(2).strip().rstrip("^").strip()
        return label or target

    result = _LINK_MACRO_RE.sub(replace_link, result)
    result = _URL_RE.sub(replace_link, result)

    def replace_xref(match: re.Match[str]) -> str:
        inner = match.group(1)
        if "," in inner:
            _, label = inner.split(",", 1)
            return label.strip()
        target = inner.strip()
        if xref_labels is not None:
            return xref_labels.get(target, "")
        return ""

    result = _XREF_RE.sub(replace_xref, result)
    result = _INDEX_TERM_RE.sub("", result)
    result = _STRONG_RE.sub(r"\1", result)
    result = _EM_RE.sub(r"\1", result)
    result = _BOLD_RE.sub(r"\1", result)
    result = _ITALIC_RE.sub(r"\1", result)
    result = _PLUS_RE.sub(r"\1", result)
    result = _SUP_RE.sub(r"^\1", result)
    result = _ESCAPE_RE.sub(r"\1", result)
    result = _PLACEHOLDER_RE.sub(lambda m: code_spans[int(m.group(1))], result)
    return _WHITESPACE_RE.sub(" ", result).strip()


def _split_table_cells(row: str) -> list[str]:
    """Разбить строку таблицы на ячейки по ``|`` вне инлайн-кода."""
    cells: list[str] = []
    buf: list[str] = []
    in_code = False
    escaped = False
    for char in row.strip():
        if escaped:
            buf.append(char)
            escaped = False
            continue
        if char == "\\":
            escaped = True
            buf.append(char)
            continue
        if char == "`":
            in_code = not in_code
            buf.append(char)
            continue
        if char == "|" and not in_code:
            cells.append("".join(buf))
            buf = []
            continue
        buf.append(char)
    cells.append("".join(buf))
    if cells and cells[0].strip() == "":
        cells = cells[1:]
    return cells


def _render_table(raw_lines: list[str], xref_labels: Mapping[str, str] | None = None) -> str:
    """Преобразовать таблицу ``|===`` в плоский текст (по строке на ряд)."""
    rows: list[list[str]] = []
    for line in raw_lines:
        if line.lstrip().startswith("|"):
            rows.append(_split_table_cells(line))
        elif line.strip() and rows:
            rows[-1][-1] = rows[-1][-1].rstrip() + " " + line.strip()

    out_rows: list[str] = []
    for cells in rows:
        cleaned = [clean_inline(cell, xref_labels) for cell in cells]
        row = " | ".join(cleaned).strip(" |")
        if row.strip():
            out_rows.append(row)
    return "\n".join(out_rows)


def _anchor_from_line(line: str) -> str | None:
    match = _ANCHOR_BRACKET_RE.match(line)
    if match:
        return match.group(1).split(",", 1)[0].strip()
    match = _ANCHOR_HASH_RE.match(line)
    if match:
        return match.group(1).strip()
    return None


def parse_document(
    document: Document,
    xref_labels: Mapping[str, str] | None = None,
    *,
    anchor_labels: dict[str, str] | None = None,
) -> list[Section]:
    """Разобрать документ на разделы в порядке следования заголовков.

    ``xref_labels`` используется для подстановки заголовков вместо ссылок
    ``<<target>>``. Если передан ``anchor_labels``, парсер пополняет его
    соответствиями «якорь → заголовок раздела/блока» (для двухпроходного
    разбора корпуса в :func:`parse_corpus`).
    """
    drafts: list[_Draft] = []
    stack: list[_Draft] = []
    used_ids: set[str] = set()
    root_key: str | None = None

    current: _Draft | None = None

    paragraph: list[str] = []
    list_buf: list[str] = []
    pending_anchor: str | None = None
    pending_title: str | None = None

    listing_delim: str | None = None
    listing_lines: list[str] = []
    table_delim: str | None = None
    table_lines: list[str] = []
    example_delim: str | None = None

    def register_label(anchor: str | None, label: str, section_id: str | None = None) -> None:
        if anchor_labels is None or not label:
            return
        if anchor:
            anchor_labels.setdefault(anchor, label)
            anchor_labels.setdefault(f"{document.doc_id}#{anchor}", label)
        if section_id:
            anchor_labels.setdefault(section_id, label)

    def add_block(text: str) -> None:
        if current is not None and text and text.strip():
            current.blocks.append(text.strip("\n"))

    def flush_paragraph() -> None:
        if paragraph:
            joined = " ".join(part for part in paragraph if part)
            paragraph.clear()
            add_block(joined)

    def flush_list() -> None:
        if list_buf:
            add_block("\n".join(list_buf))
            list_buf.clear()

    def emit_title_if_any() -> None:
        nonlocal pending_title
        if pending_title:
            add_block(pending_title)
            pending_title = None

    for source_line in document.lines:
        raw = source_line.text
        stripped = raw.strip()

        # --- Содержимое код-блока -----------------------------------------
        if listing_delim is not None:
            if stripped == listing_delim:
                add_block("\n".join(listing_lines))
                listing_lines.clear()
                listing_delim = None
            else:
                listing_lines.append(raw)
            continue

        # --- Содержимое таблицы -------------------------------------------
        if table_delim is not None:
            if stripped == table_delim:
                add_block(_render_table(table_lines, xref_labels))
                table_lines.clear()
                table_delim = None
            else:
                table_lines.append(raw)
            continue

        # --- Конец example-блока ------------------------------------------
        if example_delim is not None and stripped == example_delim:
            example_delim = None
            continue

        # --- Пустая строка ------------------------------------------------
        if stripped == "":
            flush_paragraph()
            flush_list()
            pending_title = None
            continue

        # --- Якоря и атрибуты блока ---------------------------------------
        anchor = _anchor_from_line(stripped)
        if anchor is not None:
            pending_anchor = anchor
            continue

        if _ATTR_LINE_RE.match(stripped):
            continue

        if _CONDITIONAL_RE.match(stripped) or _ATTR_ENTRY_RE.match(raw):
            continue

        # --- Заголовок раздела --------------------------------------------
        heading = _HEADING_RE.match(raw)
        if heading is not None and example_delim is None:
            flush_paragraph()
            flush_list()
            level = len(heading.group(1))
            title = clean_inline(heading.group(2), xref_labels) or heading.group(2).strip()

            while stack and stack[-1].level >= level:
                stack.pop()

            path = (stack[-1].path if stack else ()) + (title,)
            if root_key is None:
                root_key = document.doc_id
                base_id = root_key
            else:
                base_id = f"{root_key}#{pending_anchor or slugify(title)}"

            section_id = base_id
            suffix = 2
            while section_id in used_ids:
                section_id = f"{base_id}-{suffix}"
                suffix += 1
            used_ids.add(section_id)
            register_label(pending_anchor, title, section_id)

            draft = _Draft(
                section_id=section_id,
                doc_id=document.doc_id,
                title=title,
                level=level,
                anchor=pending_anchor,
                path=path,
                source_file=source_line.file,
            )
            drafts.append(draft)
            stack.append(draft)
            current = draft

            paragraph.clear()
            list_buf.clear()
            pending_anchor = None
            pending_title = None
            continue

        # --- Заголовок блока (``.Название``) --------------------------------
        if _BLOCK_TITLE_RE.match(stripped) and not stripped.startswith(".."):
            flush_paragraph()
            flush_list()
            pending_title = clean_inline(stripped[1:], xref_labels)
            register_label(pending_anchor, pending_title)
            pending_anchor = None
            continue

        # --- Изображения ---------------------------------------------------
        if _IMAGE_BLOCK_RE.match(stripped):
            flush_paragraph()
            flush_list()
            if pending_anchor and anchor_labels is not None:
                alt_match = _IMAGE_ALT_RE.match(stripped)
                alt = alt_match.group(1).strip() if alt_match else ""
                if len(alt) >= 2 and alt.startswith('"') and alt.endswith('"'):
                    alt = alt[1:-1]
                register_label(pending_anchor, clean_inline(alt, xref_labels))
            pending_title = None
            pending_anchor = None
            continue

        # --- Делимитеры блоков ---------------------------------------------
        if _TABLE_DELIM_RE.match(stripped):
            flush_paragraph()
            flush_list()
            emit_title_if_any()
            table_delim = stripped
            table_lines = []
            pending_anchor = None
            continue

        if _LISTING_DELIM_RE.match(stripped):
            flush_paragraph()
            flush_list()
            emit_title_if_any()
            listing_delim = stripped
            listing_lines = []
            pending_anchor = None
            continue

        if _EXAMPLE_DELIM_RE.match(stripped):
            if example_delim is None:
                flush_paragraph()
                flush_list()
                emit_title_if_any()
                example_delim = stripped
                pending_anchor = None
            # Иначе это строка-разделитель внутри example-блока — игнорируем
            continue

        # --- Пункты списков -----------------------------------------------
        list_match = _LIST_ITEM_RE.match(raw)
        if list_match:
            flush_paragraph()
            if pending_title:
                add_block(pending_title)
                pending_title = None
            pending_anchor = None
            marker = list_match.group(1)
            item_text = clean_inline(list_match.group(2), xref_labels)
            if not item_text:
                continue
            prefix = f"{marker} " if marker.endswith(".") else "- "
            list_buf.append(prefix + item_text)
            continue

        # --- Обычный текст -------------------------------------------------
        pending_anchor = None
        text = clean_inline(raw, xref_labels)
        if not text:
            continue
        if pending_title:
            add_block(pending_title)
            pending_title = None
        if list_buf and not paragraph:
            list_buf[-1] = f"{list_buf[-1]} {text}"
        else:
            paragraph.append(text)

    flush_paragraph()
    flush_list()

    return [
        Section(
            section_id=draft.section_id,
            doc_id=draft.doc_id,
            title=draft.title,
            level=draft.level,
            anchor=draft.anchor,
            path=draft.path,
            source_file=draft.source_file,
            text="\n\n".join(draft.blocks).strip(),
        )
        for draft in drafts
    ]


def parse_corpus(corpus_root: Path | str) -> list[Section]:
    """Загрузить основные документы корпуса и разобрать их на разделы.

    Разбор двухпроходный: первый проход собирает заголовки якорей и блоков
    всего корпуса, второй — подставляет их в перекрёстные ссылки ``<<...>>``.
    """
    documents = load_documents(Path(corpus_root))
    xref_labels: dict[str, str] = {}
    for document in documents:
        parse_document(document, anchor_labels=xref_labels)

    sections: list[Section] = []
    for document in documents:
        sections.extend(parse_document(document, xref_labels=xref_labels))
    return sections
