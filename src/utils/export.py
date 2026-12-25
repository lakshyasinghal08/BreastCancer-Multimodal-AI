"""Unified artifact export, XML/XLSX serialization, and hashing utilities."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.paths import ensure_dir

PathLike = Union[str, Path]


def compute_sha256(filepath: PathLike, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file without reading it all into memory."""
    target = Path(filepath)
    if not target.exists():
        raise FileNotFoundError(f"Cannot hash missing file: {target}")
    digest = hashlib.sha256()
    with open(target, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _escape_xml(val: Any) -> str:
    return (
        str(val)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _col_to_letter(col_idx: int) -> str:
    result = ""
    while col_idx >= 0:
        result = chr(col_idx % 26 + 65) + result
        col_idx = col_idx // 26 - 1
    return result


def write_openxml_xlsx(df: pd.DataFrame, out_path: PathLike, sheet_name: str = "Data") -> Path:
    """Write a DataFrame to an OpenXML .xlsx file using Python standard library only."""
    target = Path(out_path)
    ensure_dir(target.parent)

    clean_df = df.copy()
    for col in clean_df.columns:
        if clean_df[col].dtype == object:
            clean_df[col] = clean_df[col].apply(
                lambda x: ", ".join(str(i) for i in x) if isinstance(x, (list, tuple, np.ndarray)) else x
            )

    row_xmls = []
    header_cells = [
        f'<c r="{_col_to_letter(c_idx)}1" t="inlineStr"><is><t>{_escape_xml(col)}</t></is></c>'
        for c_idx, col in enumerate(clean_df.columns)
    ]
    row_xmls.append(f'<row r="1">{"".join(header_cells)}</row>')

    for r_idx, (_, row) in enumerate(clean_df.iterrows(), start=2):
        cells = []
        for c_idx, val in enumerate(row):
            ref = f"{_col_to_letter(c_idx)}{r_idx}"
            if pd.isna(val):
                cells.append(f'<c r="{ref}"/>')
            elif isinstance(val, (bool, np.bool_)):
                cells.append(f'<c r="{ref}" t="b"><v>{1 if val else 0}</v></c>')
            elif isinstance(val, (int, float, np.integer, np.floating)) and not (
                isinstance(val, float) and (math.isnan(val) or math.isinf(val))
            ):
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{_escape_xml(val)}</t></is></c>')
        row_xmls.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">\n'
        f'  <sheetData>{"".join(row_xmls)}</sheetData>\n'
        "</worksheet>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">\n'
        f'  <sheets><sheet name="{_escape_xml(sheet_name[:31])}" sheetId="1" r:id="rId1"/></sheets>\n'
        "</workbook>"
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="xml" ContentType="application/xml"/>\n'
        '  <Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>\n'
        '  <Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>\n'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>\n'
        "</Relationships>"
    )
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>\n'
        "</Relationships>"
    )

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return target


def save_table(
    df: pd.DataFrame,
    output_dir: PathLike,
    base_filename: str,
    formats: Iterable[str] = ("csv", "xlsx", "md", "tex"),
    caption: Optional[str] = None,
) -> Dict[str, Path]:
    """Export a DataFrame once into canonical directory formats without mirror duplication."""
    target_dir = ensure_dir(output_dir)
    exported: Dict[str, Path] = {}

    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        out_path = target_dir / f"{base_filename}.{ext}"
        if ext == "csv":
            df.to_csv(out_path, index=False)
        elif ext == "xlsx":
            write_openxml_xlsx(df, out_path)
        elif ext == "md":
            content = f"### {caption}\n\n" if caption else ""
            content += (df.to_markdown(index=False) or "") + "\n"
            out_path.write_text(content, encoding="utf-8")
        elif ext == "tex":
            latex = df.to_latex(index=False, escape=True, caption=caption) or ""
            out_path.write_text(latex, encoding="utf-8")
        else:
            raise ValueError(f"Unsupported table export format: {fmt}")
        exported[ext] = out_path
    return exported


def save_figure(
    fig: matplotlib.figure.Figure,
    output_dir: PathLike,
    base_filename: str,
    dpi: int = 300,
    formats: Iterable[str] = ("png", "svg", "pdf"),
    close_after: bool = True,
) -> Dict[str, Path]:
    """Save a matplotlib Figure to canonical directory formats."""
    target_dir = ensure_dir(output_dir)
    exported: Dict[str, Path] = {}
    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        out_path = target_dir / f"{base_filename}.{ext}"
        fig.savefig(out_path, dpi=dpi, format=ext, bbox_inches="tight")
        exported[ext] = out_path
    if close_after:
        plt.close(fig)
    return exported


def save_json(data: Any, out_path: PathLike, indent: int = 2) -> Path:
    """Serialize data safely to UTF-8 JSON."""
    target = Path(out_path)
    ensure_dir(target.parent)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=indent, default=str)
    return target
