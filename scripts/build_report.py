"""Generate the formal 28–32 page academic Vietnamese Word report for MTH10317.

Reads live experimental CSV tables from ``outputs/tables/``, dataset metadata
from ``data/``, embeds all 7 300-DPI figures from ``outputs/figures/``, and
optionally extracts university/faculty logos from ``template_sample.docx`` if
present in the workspace root.

Output:
    outputs/Report_MTH10317_21110304.docx
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Any, Sequence

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
OUTPUT_DOCX = ROOT_DIR / "outputs" / "Report_MTH10317_21110304.docx"
TEMPLATE_SAMPLE = ROOT_DIR / "template_sample.docx"

NAVY_HEX = "1B365D"
SLATE_HEX = "2C3E50"
ZEBRA_HEX = "F4F6F9"
CODE_BG_HEX = "F7F7F7"
BORDER_HEX = "CBD5E1"
CODE_BORDER_HEX = "D0D7DE"

NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
SLATE_RGB = RGBColor(0x2C, 0x3E, 0x50)
TEXT_RGB = RGBColor(0x1A, 0x1A, 0x1A)
MUTED_RGB = RGBColor(0x55, 0x5E, 0x6B)
WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)

FONT_BODY = "Times New Roman"
FONT_CODE = "Consolas"


# ---------------------------------------------------------------------------
# Low-level XML & Styling Helpers
# ---------------------------------------------------------------------------


def set_run_font(
    run: Any,
    font_name: str = FONT_BODY,
    size_pt: float | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
    color: RGBColor | None = None,
) -> None:
    """Apply font family across all Word XML attributes (ascii/hAnsi/cs/eastAsia)."""
    run.font.name = font_name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:cs"), font_name)
    rFonts.set(qn("w:eastAsia"), font_name)

    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def set_style_font(
    style: Any,
    font_name: str = FONT_BODY,
    size_pt: float = 13.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = TEXT_RGB,
) -> None:
    """Configure a paragraph style's complete XML font definition."""
    style.font.name = font_name
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = color

    rPr = style._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:cs"), font_name)
    rFonts.set(qn("w:eastAsia"), font_name)


def configure_page_setup(section: Any) -> None:
    """Configure A4 dimensions and HCMUS standard margins."""
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)


def set_double_page_border(section: Any) -> None:
    """Apply a clean double-line navy page border to the cover page section only."""
    sectPr = section._sectPr
    existing = sectPr.find(qn("w:pgBorders"))
    if existing is not None:
        sectPr.remove(existing)
    pgBorders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        f'  <w:top w:val="double" w:sz="12" w:space="24" w:color="{NAVY_HEX}"/>'
        f'  <w:left w:val="double" w:sz="12" w:space="24" w:color="{NAVY_HEX}"/>'
        f'  <w:bottom w:val="double" w:sz="12" w:space="24" w:color="{NAVY_HEX}"/>'
        f'  <w:right w:val="double" w:sz="12" w:space="24" w:color="{NAVY_HEX}"/>'
        f"</w:pgBorders>"
    )
    sectPr.append(pgBorders)


def clear_page_border(section: Any) -> None:
    """Ensure no page border exists on body sections."""
    sectPr = section._sectPr
    existing = sectPr.find(qn("w:pgBorders"))
    if existing is not None:
        sectPr.remove(existing)


def enable_update_fields_on_open(doc: Document) -> None:
    """Instruct Word to refresh TOC and page fields automatically when opened."""
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        el = OxmlElement("w:updateFields")
        el.set(qn("w:val"), "true")
        settings.append(el)


def add_field(paragraph: Any, instr: str, placeholder: str = "", font_size: float = 11.0) -> None:
    """Insert a Word complex field (e.g., PAGE, TOC) into a paragraph."""
    run_begin = paragraph.add_run()
    set_run_font(run_begin, FONT_BODY, font_size)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = paragraph.add_run()
    set_run_font(run_instr, FONT_BODY, font_size)
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = f" {instr} "
    run_instr._r.append(instr_el)

    run_sep = paragraph.add_run()
    set_run_font(run_sep, FONT_BODY, font_size)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    if placeholder:
        run_ph = paragraph.add_run(placeholder)
        set_run_font(run_ph, FONT_BODY, font_size, italic=True, color=MUTED_RGB)

    run_end = paragraph.add_run()
    set_run_font(run_end, FONT_BODY, font_size)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


def set_section_page_start(section: Any, start: int = 1) -> None:
    """Restart Arabic page numbering at ``start`` for the given section."""
    sectPr = section._sectPr
    pgNumType = sectPr.find(qn("w:pgNumType"))
    if pgNumType is None:
        pgNumType = OxmlElement("w:pgNumType")
        sectPr.append(pgNumType)
    pgNumType.set(qn("w:start"), str(start))


def set_cell_shading(cell: Any, fill_hex: str) -> None:
    """Set table cell background fill color."""
    tcPr = cell._tc.get_or_add_tcPr()
    existing = tcPr.find(qn("w:shd"))
    if existing is not None:
        tcPr.remove(existing)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(
    cell: Any, top: int = 55, bottom: int = 55, left: int = 85, right: int = 85
) -> None:
    """Set cell padding in dxa (1 pt = 20 dxa)."""
    tcPr = cell._tc.get_or_add_tcPr()
    existing = tcPr.find(qn("w:tcMar"))
    if existing is not None:
        tcPr.remove(existing)
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'  <w:top w:w="{top}" w:type="dxa"/>'
        f'  <w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'  <w:left w:w="{left}" w:type="dxa"/>'
        f'  <w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def set_table_borders(table: Any, color: str = BORDER_HEX, sz: str = "4") -> None:
    """Set subtle solid borders on a table."""
    tblPr = table._tbl.tblPr
    existing = tblPr.find(qn("w:tblBorders"))
    if existing is not None:
        tblPr.remove(existing)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def set_table_borderless(table: Any) -> None:
    """Remove all borders from a layout table."""
    tblPr = table._tbl.tblPr
    existing = tblPr.find(qn("w:tblBorders"))
    if existing is not None:
        tblPr.remove(existing)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def apply_fixed_table_layout(table: Any, col_widths_cm: Sequence[float]) -> None:
    """Enforce exact column widths in Word & LibreOffice via tblLayout=fixed, tblGrid, and tcW."""
    # 1 cm = 566.9291 dxa (1 inch = 1440 dxa, 1 inch = 2.54 cm)
    dxa_widths = [int(round(w * 1440.0 / 2.54)) for w in col_widths_cm]
    total_dxa = sum(dxa_widths)

    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        existing = tblPr.find(qn(tag))
        if existing is not None:
            tblPr.remove(existing)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)

    # Rebuild tblGrid
    old_grid = table._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        table._tbl.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for w_dxa in dxa_widths:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w_dxa))
        new_grid.append(gc)
    tblPr.addnext(new_grid)

    # Set explicit tcW on every cell
    for row in table.rows:
        for cell, w_dxa in zip(row.cells, dxa_widths):
            tcPr = cell._tc.get_or_add_tcPr()
            existing_w = tcPr.find(qn("w:tcW"))
            if existing_w is not None:
                tcPr.remove(existing_w)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(w_dxa))
            tcW.set(qn("w:type"), "dxa")
            tcPr.insert(0, tcW)


def set_row_cant_split(row: Any) -> None:
    """Prevent a table row from splitting across page boundaries."""
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row: Any) -> None:
    """Repeat a table header row automatically across page breaks."""
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def set_paragraph_bottom_border(paragraph: Any, color: str = NAVY_HEX, sz: str = "6") -> None:
    """Add a clean bottom divider rule beneath a paragraph."""
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


def add_tiny_gap(doc: Document, pt: float = 4.0) -> None:
    """Insert a tiny non-intrusive vertical spacer between block tables."""
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(pt)
    p.paragraph_format.line_spacing = Pt(2)
    r = p.add_run("")
    set_run_font(r, FONT_BODY, 2.0)


def configure_styles(doc: Document) -> None:
    """Set up Normal and Heading 1/2/3 styles strictly to report standards."""
    normal = doc.styles["Normal"]
    set_style_font(normal, FONT_BODY, 13.0, bold=False, italic=False, color=TEXT_RGB)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.first_line_indent = Cm(1.0)

    h1 = doc.styles["Heading 1"]
    set_style_font(h1, FONT_BODY, 15.0, bold=True, italic=False, color=NAVY_RGB)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h1.paragraph_format.line_spacing = 1.2
    h1.paragraph_format.space_before = Pt(0)
    h1.paragraph_format.space_after = Pt(10)
    h1.paragraph_format.first_line_indent = Cm(0)
    h1.paragraph_format.page_break_before = True
    h1.paragraph_format.keep_with_next = True

    h2 = doc.styles["Heading 2"]
    set_style_font(h2, FONT_BODY, 13.5, bold=True, italic=False, color=NAVY_RGB)
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.line_spacing = 1.2
    h2.paragraph_format.space_before = Pt(10)
    h2.paragraph_format.space_after = Pt(5)
    h2.paragraph_format.first_line_indent = Cm(0)
    h2.paragraph_format.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    set_style_font(h3, FONT_BODY, 13.0, bold=True, italic=True, color=SLATE_RGB)
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3.paragraph_format.line_spacing = 1.2
    h3.paragraph_format.space_before = Pt(7)
    h3.paragraph_format.space_after = Pt(4)
    h3.paragraph_format.first_line_indent = Cm(0)
    h3.paragraph_format.keep_with_next = True


# ---------------------------------------------------------------------------
# High-level Content Builders
# ---------------------------------------------------------------------------


def add_chapter_heading(doc: Document, title: str, *, page_break: bool = True) -> Any:
    """Insert a Heading 1 chapter heading (15 pt Bold UPPERCASE #1B365D)."""
    p = doc.add_heading(title.upper(), level=1)
    p.paragraph_format.page_break_before = page_break
    p.paragraph_format.first_line_indent = Cm(0)
    for run in p.runs:
        set_run_font(run, FONT_BODY, 15.0, bold=True, italic=False, color=NAVY_RGB)
    set_paragraph_bottom_border(p, color=NAVY_HEX, sz="8")
    return p


def add_h2(doc: Document, title: str) -> Any:
    """Insert a Heading 2 section heading (13.5 pt Bold #1B365D)."""
    p = doc.add_heading(title, level=2)
    p.paragraph_format.first_line_indent = Cm(0)
    for run in p.runs:
        set_run_font(run, FONT_BODY, 13.5, bold=True, italic=False, color=NAVY_RGB)
    return p


def add_h3(doc: Document, title: str) -> Any:
    """Insert a Heading 3 subsection heading (13 pt Bold Italic #2C3E50)."""
    p = doc.add_heading(title, level=3)
    p.paragraph_format.first_line_indent = Cm(0)
    for run in p.runs:
        set_run_font(run, FONT_BODY, 13.0, bold=True, italic=True, color=SLATE_RGB)
    return p


def add_front_heading(doc: Document, title: str, *, page_break: bool = False) -> Any:
    """Insert an unnumbered front-matter title (excluded from Word TOC)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(4 if not page_break else 0)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.page_break_before = page_break
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title.upper())
    set_run_font(r, FONT_BODY, 15.0, bold=True, italic=False, color=NAVY_RGB)
    set_paragraph_bottom_border(p, color=NAVY_HEX, sz="6")
    return p


def add_body(doc: Document, text: str, *, indent: bool = True, space_after: float = 6.0) -> Any:
    """Insert a standard justified body paragraph (13 pt Times New Roman, 1.35 spacing)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.first_line_indent = Cm(1.0) if indent else Cm(0)
    _append_rich_runs(p, text, base_size=13.0)
    return p


def add_bullet(doc: Document, lead_bold: str, text: str) -> Any:
    """Insert a hanging-indent academic bullet item."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Cm(1.1)
    p.paragraph_format.first_line_indent = Cm(-0.4)

    r_bul = p.add_run("• ")
    set_run_font(r_bul, FONT_BODY, 13.0, bold=True, color=NAVY_RGB)
    if lead_bold:
        r_lead = p.add_run(lead_bold)
        set_run_font(r_lead, FONT_BODY, 13.0, bold=True, color=TEXT_RGB)
    _append_rich_runs(p, text, base_size=13.0)
    return p


def _append_rich_runs(
    paragraph: Any, text: str, base_size: float = 13.0, *, bold_ctx: bool = False
) -> None:
    """Parse lightweight inline **bold** and `code` tokens (including nested code in bold)."""
    i = 0
    n = len(text)
    buf: list[str] = []

    def flush() -> None:
        if buf:
            r = paragraph.add_run("".join(buf))
            set_run_font(r, FONT_BODY, base_size, bold=bold_ctx, color=TEXT_RGB)
            buf.clear()

    while i < n:
        if not bold_ctx and text[i : i + 2] == "**":
            end = text.find("**", i + 2)
            if end != -1:
                flush()
                _append_rich_runs(paragraph, text[i + 2 : end], base_size=base_size, bold_ctx=True)
                i = end + 2
                continue
        if text[i] == "`":
            end = text.find("`", i + 1)
            if end != -1:
                flush()
                r = paragraph.add_run(text[i + 1 : end])
                set_run_font(
                    r,
                    FONT_CODE,
                    max(base_size - 2.0, 9.5),
                    bold=bold_ctx,
                    color=SLATE_RGB,
                )
                i = end + 1
                continue
        buf.append(text[i])
        i += 1
    flush()


def add_equation(doc: Document, expr: str, number: str) -> None:
    """Add a centered Unicode math equation with a right-aligned equation number."""
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borderless(tbl)
    row = tbl.rows[0]
    set_row_cant_split(row)

    widths = (Cm(1.4), Cm(13.2), Cm(1.4))
    apply_fixed_table_layout(tbl, [1.4, 13.2, 1.4])
    for cell, w in zip(row.cells, widths):
        cell.width = w
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=25, bottom=25, left=30, right=30)

    p_left = row.cells[0].paragraphs[0]
    p_left.paragraph_format.first_line_indent = Cm(0)
    p_left.paragraph_format.space_after = Pt(0)

    p_eq = row.cells[1].paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.first_line_indent = Cm(0)
    p_eq.paragraph_format.space_before = Pt(0)
    p_eq.paragraph_format.space_after = Pt(0)
    p_eq.paragraph_format.line_spacing = 1.15
    r_eq = p_eq.add_run(expr)
    set_run_font(r_eq, FONT_BODY, 12.5, italic=True, color=TEXT_RGB)

    p_num = row.cells[2].paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.first_line_indent = Cm(0)
    p_num.paragraph_format.space_before = Pt(0)
    p_num.paragraph_format.space_after = Pt(0)
    r_num = p_num.add_run(f"({number})")
    set_run_font(r_num, FONT_BODY, 12.0, color=SLATE_RGB)

    add_tiny_gap(doc, pt=3.0)


def add_code_box(doc: Document, title: str | None, code_text: str) -> None:
    """Add a shaded #F7F7F7 bordered box with Consolas 10 pt code or pseudocode."""
    if title:
        p_t = doc.add_paragraph()
        p_t.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_t.paragraph_format.first_line_indent = Cm(0)
        p_t.paragraph_format.space_before = Pt(4)
        p_t.paragraph_format.space_after = Pt(2)
        p_t.paragraph_format.keep_with_next = True
        rt = p_t.add_run(title)
        set_run_font(rt, FONT_BODY, 11.5, bold=True, italic=True, color=SLATE_RGB)

    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    apply_fixed_table_layout(tbl, [16.0])
    set_cell_shading(cell, CODE_BG_HEX)
    set_cell_margins(cell, top=75, bottom=75, left=140, right=120)
    set_row_cant_split(tbl.rows[0])

    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{CODE_BORDER_HEX}"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{CODE_BORDER_HEX}"/>'
        f'  <w:left w:val="single" w:sz="18" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{CODE_BORDER_HEX}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(code_text.strip("\n"))
    set_run_font(r, FONT_CODE, 10.0, color=TEXT_RGB)

    add_tiny_gap(doc, pt=4.0)


def add_styled_table(
    doc: Document,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_cm: Sequence[float] | None = None,
    alignments: Sequence[WD_ALIGN_PARAGRAPH] | None = None,
    body_font_pt: float = 10.5,
    header_font_pt: float = 11.5,
    cell_pad_v: int = 50,
) -> Any:
    """Create a navy-header zebra-striped academic table with repeat header & cantSplit."""
    if caption:
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.first_line_indent = Cm(0)
        p_cap.paragraph_format.space_before = Pt(6)
        p_cap.paragraph_format.space_after = Pt(3)
        p_cap.paragraph_format.keep_with_next = True
        if ":" in caption:
            prefix, rest = caption.split(":", 1)
            r1 = p_cap.add_run(prefix + ":")
            set_run_font(r1, FONT_BODY, 11.5, bold=True, color=NAVY_RGB)
            r2 = p_cap.add_run(rest)
            set_run_font(r2, FONT_BODY, 11.5, italic=True, color=TEXT_RGB)
        else:
            r1 = p_cap.add_run(caption)
            set_run_font(r1, FONT_BODY, 11.5, bold=True, color=NAVY_RGB)

    n_cols = len(headers)
    tbl = doc.add_table(rows=1 + len(rows), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    if col_widths_cm is None:
        w = 16.0 / n_cols
        col_widths_cm = [w] * n_cols
    apply_fixed_table_layout(tbl, col_widths_cm)

    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, NAVY_HEX)
        set_cell_margins(cell, top=65, bottom=65, left=70, right=70)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h_text))
        set_run_font(r, FONT_BODY, header_font_pt, bold=True, color=WHITE_RGB)

    for idx, row_vals in enumerate(rows):
        row = tbl.rows[idx + 1]
        set_row_cant_split(row)
        is_zebra = idx % 2 == 1
        is_summary = (
            len(row_vals) > 0
            and str(row_vals[0]).strip().startswith(("Tổng", "Overall", "Trung bình"))
        )
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_summary:
                set_cell_shading(cell, "E6ECF5")
            elif is_zebra:
                set_cell_shading(cell, ZEBRA_HEX)
            set_cell_margins(cell, top=cell_pad_v, bottom=cell_pad_v, left=70, right=70)
            p = cell.paragraphs[0]
            p.alignment = (
                alignments[j]
                if alignments is not None and j < len(alignments)
                else WD_ALIGN_PARAGRAPH.LEFT
            )
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            set_run_font(r, FONT_BODY, body_font_pt, bold=is_summary, color=TEXT_RGB)

    add_tiny_gap(doc, pt=4.0)
    return tbl


def add_figure(doc: Document, filename: str, caption: str, width_cm: float = 14.5) -> None:
    """Embed a centered figure from outputs/figures/ with a caption kept together."""
    fig_path = FIGURES_DIR / filename
    if not fig_path.is_file():
        raise FileNotFoundError(f"Required figure not found: {fig_path}")

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Cm(0)
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(fig_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.first_line_indent = Cm(0)
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(7)
    p_cap.paragraph_format.line_spacing = 1.15
    if ":" in caption:
        prefix, rest = caption.split(":", 1)
        r1 = p_cap.add_run(prefix + ":")
        set_run_font(r1, FONT_BODY, 11.5, bold=True, italic=True, color=NAVY_RGB)
        r2 = p_cap.add_run(rest)
        set_run_font(r2, FONT_BODY, 11.5, italic=True, color=TEXT_RGB)
    else:
        r1 = p_cap.add_run(caption)
        set_run_font(r1, FONT_BODY, 11.5, italic=True, color=TEXT_RGB)


# ---------------------------------------------------------------------------
# Logo Extraction & CSV Loaders
# ---------------------------------------------------------------------------


def extract_template_logos() -> list[tuple[str, bytes]]:
    """Extract university and faculty logos from template_sample.docx if available."""
    if not TEMPLATE_SAMPLE.is_file():
        return []
    logos: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(TEMPLATE_SAMPLE, "r") as zf:
        media_files = sorted(
            name
            for name in zf.namelist()
            if name.startswith("word/media/")
            and name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif"))
        )
        for name in media_files[:2]:
            logos.append((Path(name).name, zf.read(name)))
    return logos


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into a list of row dicts."""
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Cover Page & Front Matter
# ---------------------------------------------------------------------------


def build_cover_page(doc: Document, logos: list[tuple[str, bytes]]) -> None:
    """Build Section 1: Formal HCMUS individual project cover page (strictly 1 page)."""
    sec1 = doc.sections[0]
    configure_page_setup(sec1)
    set_double_page_border(sec1)

    has_logos = len(logos) >= 2
    if has_logos:
        logo_tbl = doc.add_table(rows=1, cols=2)
        logo_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        logo_tbl.autofit = False
        set_table_borderless(logo_tbl)
        set_row_cant_split(logo_tbl.rows[0])

        c_left, c_right = logo_tbl.rows[0].cells
        apply_fixed_table_layout(logo_tbl, [8.0, 8.0])

        pl = c_left.paragraphs[0]
        pl.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pl.paragraph_format.first_line_indent = Cm(0)
        pl.paragraph_format.space_after = Pt(0)
        pl.add_run().add_picture(io.BytesIO(logos[0][1]), height=Cm(2.1))

        pr = c_right.paragraphs[0]
        pr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        pr.paragraph_format.first_line_indent = Cm(0)
        pr.paragraph_format.space_after = Pt(0)
        pr.add_run().add_picture(io.BytesIO(logos[1][1]), height=Cm(2.1))

    header_lines = [
        ("ĐẠI HỌC QUỐC GIA TP.HCM", 13.5, True, NAVY_RGB, 2),
        ("TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN", 14.0, True, NAVY_RGB, 2),
        ("Khoa Toán – Tin học", 13.5, True, SLATE_RGB, 6),
    ]
    for idx, (text, sz, bld, col, sp_after) in enumerate(header_lines):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(6 if (idx == 0 and not has_logos) else 0)
        p.paragraph_format.space_after = Pt(sp_after)
        p.paragraph_format.line_spacing = 1.2
        r = p.add_run(text)
        set_run_font(r, FONT_BODY, sz, bold=bld, color=col)
        if idx == 2:
            set_paragraph_bottom_border(p, color=NAVY_HEX, sz="8")

    p_type = doc.add_paragraph()
    p_type.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_type.paragraph_format.first_line_indent = Cm(0)
    p_type.paragraph_format.space_before = Pt(36 if not has_logos else 22)
    p_type.paragraph_format.space_after = Pt(10)
    r_type = p_type.add_run("BÁO CÁO ĐỒ ÁN CUỐI KỲ")
    set_run_font(r_type, FONT_BODY, 20.0, bold=True, color=NAVY_RGB)

    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_course.paragraph_format.first_line_indent = Cm(0)
    p_course.paragraph_format.space_after = Pt(22)
    r_c1 = p_course.add_run("Tên môn học: ")
    set_run_font(r_c1, FONT_BODY, 14.0, bold=False, color=TEXT_RGB)
    r_c2 = p_course.add_run("PHÂN TÍCH XỬ LÝ ẢNH (MTH10317)")
    set_run_font(r_c2, FONT_BODY, 14.0, bold=True, color=SLATE_RGB)

    title_tbl = doc.add_table(rows=1, cols=1)
    title_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    title_tbl.autofit = False
    t_cell = title_tbl.cell(0, 0)
    apply_fixed_table_layout(title_tbl, [15.2])
    set_cell_shading(t_cell, ZEBRA_HEX)
    set_cell_margins(t_cell, top=160, bottom=160, left=160, right=160)
    set_row_cant_split(title_tbl.rows[0])

    tblPr = title_tbl._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'  <w:top w:val="single" w:sz="12" w:space="0" w:color="{NAVY_HEX}"/>'
            f'  <w:bottom w:val="single" w:sz="12" w:space="0" w:color="{NAVY_HEX}"/>'
            f'  <w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            f'  <w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            f"</w:tblBorders>"
        )
    )

    pt_lbl = t_cell.paragraphs[0]
    pt_lbl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt_lbl.paragraph_format.first_line_indent = Cm(0)
    pt_lbl.paragraph_format.space_after = Pt(6)
    rt_lbl = pt_lbl.add_run("TÊN ĐỀ TÀI")
    set_run_font(rt_lbl, FONT_BODY, 13.0, bold=True, color=SLATE_RGB)

    pt_main = t_cell.add_paragraph()
    pt_main.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt_main.paragraph_format.first_line_indent = Cm(0)
    pt_main.paragraph_format.line_spacing = 1.35
    pt_main.paragraph_format.space_after = Pt(0)
    rt_main = pt_main.add_run(
        "XÂY DỰNG HỆ THỐNG ĐẾM VÀ PHÂN TÍCH HÌNH DÁNG VẬT THỂ TỪ CON SỐ KHÔNG "
        "BẰNG XỬ LÝ ẢNH NHỊ PHÂN VÀ GÁN NHÃN THÀNH PHẦN LIÊN THÔNG"
    )
    set_run_font(rt_main, FONT_BODY, 15.0, bold=True, color=NAVY_RGB)

    p_gap = doc.add_paragraph()
    p_gap.paragraph_format.space_before = Pt(34 if not has_logos else 18)
    p_gap.paragraph_format.space_after = Pt(0)
    p_gap.paragraph_format.first_line_indent = Cm(0)

    info_rows = [
        ("Giảng viên hướng dẫn:", "Huỳnh Văn Sơn"),
        ("Sinh viên thực hiện:", "Biện Nguyễn Quang Huy — MSSV: 21110304"),
        (
            "Mã nguồn (GitHub):",
            "https://github.com/Bbien-Huyy/Object-Counter-Shape-Analyzer-Binary-CCL-From-Scratch-",
        ),
    ]
    info_tbl = doc.add_table(rows=len(info_rows), cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    info_tbl.autofit = False
    set_table_borderless(info_tbl)
    apply_fixed_table_layout(info_tbl, [5.0, 10.6])
    for r_idx, (k, v) in enumerate(info_rows):
        row = info_tbl.rows[r_idx]
        set_row_cant_split(row)
        c0, c1 = row.cells
        set_cell_margins(c0, top=55, bottom=55, left=60, right=60)
        set_cell_margins(c1, top=55, bottom=55, left=60, right=60)

        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.first_line_indent = Cm(0)
        p0.paragraph_format.space_after = Pt(0)
        rk = p0.add_run(k)
        set_run_font(rk, FONT_BODY, 13.0, bold=True, color=NAVY_RGB)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p1.paragraph_format.first_line_indent = Cm(0)
        p1.paragraph_format.space_after = Pt(0)
        is_url = v.startswith("http")
        rv = p1.add_run(v)
        set_run_font(
            rv,
            FONT_BODY,
            10.5 if is_url else 13.0,
            bold=(r_idx in (0, 1)),
            italic=is_url,
            color=SLATE_RGB if is_url else TEXT_RGB,
        )

    p_date = doc.add_paragraph()
    p_date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_date.paragraph_format.first_line_indent = Cm(0)
    p_date.paragraph_format.space_before = Pt(64 if not has_logos else 36)
    p_date.paragraph_format.space_after = Pt(0)
    r_date = p_date.add_run("Thành phố Hồ Chí Minh, tháng 12 năm 2026")
    set_run_font(r_date, FONT_BODY, 13.0, bold=True, italic=True, color=SLATE_RGB)


def setup_body_section(doc: Document) -> Any:
    """Create Section 2 with running header, centered page numbers, and no page border."""
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_page_setup(sec2)
    clear_page_border(sec2)
    set_section_page_start(sec2, 1)

    sec2.header.is_linked_to_previous = False
    sec2.footer.is_linked_to_previous = False

    hp = sec2.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.first_line_indent = Cm(0)
    hp.paragraph_format.space_after = Pt(2)
    hr = hp.add_run("Đồ án Cuối kỳ – Phân tích Xử lý Ảnh (MTH10317) | Biện Nguyễn Quang Huy (21110304)")
    set_run_font(hr, FONT_BODY, 10.0, italic=True, color=MUTED_RGB)
    set_paragraph_bottom_border(hp, color=BORDER_HEX, sz="4")

    fp = sec2.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.first_line_indent = Cm(0)
    fp.paragraph_format.space_before = Pt(2)
    fp.paragraph_format.space_after = Pt(0)
    r_pre = fp.add_run("Trang ")
    set_run_font(r_pre, FONT_BODY, 11.0, color=MUTED_RGB)
    add_field(fp, "PAGE", "1", font_size=11.0)
    return sec2


def build_front_matter(doc: Document) -> None:
    """Build MỤC LỤC (Word TOC field), DANH MỤC HÌNH ẢNH, and DANH MỤC BẢNG BIỂU."""
    add_front_heading(doc, "MỤC LỤC", page_break=False)

    p_toc = doc.add_paragraph()
    p_toc.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_toc.paragraph_format.first_line_indent = Cm(0)
    p_toc.paragraph_format.space_after = Pt(6)
    add_field(
        p_toc,
        'TOC \\o "1-3" \\h \\z \\u',
        "[Nhấp chuột phải và chọn 'Update Field' trong Microsoft Word để cập nhật số trang tự động cho Mục lục]",
        font_size=12.0,
    )

    p_note = doc.add_paragraph()
    p_note.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_note.paragraph_format.first_line_indent = Cm(0)
    p_note.paragraph_format.space_after = Pt(6)
    rn = p_note.add_run(
        "Ghi chú: Trường Mục lục tự động (TOC) bao phủ 3 cấp đề mục (Heading 1–3) và tự động cập nhật khi mở trong Word."
    )
    set_run_font(rn, FONT_BODY, 10.5, italic=True, color=MUTED_RGB)

    add_front_heading(doc, "DANH MỤC HÌNH ẢNH", page_break=True)

    figure_entries = [
        ("Hình 4.1", "So sánh CCL 4-liên thông (10 TP) và 8-liên thông (6 TP) trên lưới 8×8", "Mục 4.3"),
        ("Hình 5.1", "Thực nghiệm loại bỏ hình thái học trên ảnh nhiễu Muối-Tiêu synth_medium_02.png", "Mục 5.2.1"),
        ("Hình 5.2", "Không gian đặc trưng Circularity theo Extent trên 36 đối tượng Synthetic Easy", "Mục 5.2.2"),
        ("Hình 5.3", "Phân rã thời gian từng giai đoạn và tổng thời gian (log) Scratch vs OpenCV", "Mục 5.2.2"),
        ("Hình 5.4", "Tiến trình 6 giai đoạn xử lý trên ảnh tổng hợp synth_easy_02.png", "Mục 5.2.3"),
        ("Hình 5.5", "Tiến trình 6 giai đoạn xử lý trên ảnh chuẩn thực tế coins.png (N = 24)", "Mục 5.2.3"),
        ("Hình 5.6", "Phân tích ca lỗi vật thể dính nhau gây đếm thiếu (8/10) trên synth_hard_02.png", "Mục 5.2.3"),
    ]
    add_styled_table(
        doc,
        caption="",
        headers=["Ký hiệu", "Tên hình ảnh", "Vị trí"],
        rows=figure_entries,
        col_widths_cm=[2.2, 11.6, 2.2],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
        body_font_pt=10.5,
        header_font_pt=11.0,
        cell_pad_v=35,
    )

    add_front_heading(doc, "DANH MỤC BẢNG BIỂU", page_break=False)

    table_entries = [
        ("Bảng 1.1", "Tiêu chí nghiệm thu và kiểm chứng chất lượng toàn hệ thống", "Mục 1.3"),
        ("Bảng 2.1", "So sánh tác dụng và đặc tính của 5 phép toán hình thái học nhị phân", "Mục 2.2.2"),
        ("Bảng 2.2", "So sánh thuật toán Two-Pass (Union-Find) và thuật toán BFS (deque)", "Mục 2.3.2"),
        ("Bảng 2.3", "Giá trị lý thuyết các đặc trưng hình học của 4 hình cơ bản", "Mục 2.4"),
        ("Bảng 3.1", "Thống kê so sánh các nhóm dữ liệu thực nghiệm trong dự án", "Mục 3.1"),
        ("Bảng 3.2", "Phân bố diện tích 36 vật thể Synthetic Easy theo loại hình dáng", "Mục 3.2"),
        ("Bảng 3.3", "So sánh số thành phần trước và sau lọc hình thái học & min_area", "Mục 3.3"),
        ("Bảng 4.1", "Tổ chức kiến trúc toàn bộ module, kịch bản và thư mục dự án", "Mục 4.1"),
        ("Bảng 4.2", "Bộ luật quyết định phân loại 5 nhãn hình dáng trong classify_shape()", "Mục 4.4"),
        ("Bảng 4.3", "Tổng hợp 70 bài kiểm thử tự động theo 6 tệp kiểm thử trong tests/", "Mục 4.6"),
        ("Bảng 5.1", "Cấu hình tham số thực nghiệm chuẩn và môi trường triển khai", "Mục 5.1"),
        ("Bảng 5.2", "Kết quả đếm vật thể chi tiết trên toàn bộ 11 ảnh (dataset_results.csv)", "Mục 5.2.1"),
        ("Bảng 5.3", "Tổng hợp độ chính xác phân loại và sai số hình học trên 36 vật thể", "Mục 5.2.2"),
        ("Bảng 5.4", "Mẫu chi tiết đặc trưng hình học 10 vật thể tiêu biểu (shape_accuracy.csv)", "Mục 5.2.2"),
        ("Bảng 5.5", "Hiệu năng thời gian trung bình từng giai đoạn và tỷ lệ tăng tốc", "Mục 5.2.2"),
        ("Bảng 5.6", "Chi tiết 6 đối tượng nhãn other trên coins.png và phân tích lỗi", "Mục 5.2.3"),
    ]
    add_styled_table(
        doc,
        caption="",
        headers=["Ký hiệu", "Tên bảng biểu", "Vị trí"],
        rows=table_entries,
        col_widths_cm=[2.2, 11.6, 2.2],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
        body_font_pt=10.0,
        header_font_pt=11.0,
        cell_pad_v=30,
    )


# ---------------------------------------------------------------------------
# Chapter 1: MỞ ĐẦU
# ---------------------------------------------------------------------------


def build_chapter_1(doc: Document) -> None:
    add_chapter_heading(doc, "CHƯƠNG 1: MỞ ĐẦU", page_break=True)

    add_h2(doc, "1.1. Lý do chọn đề tài")
    add_body(
        doc,
        "Phát hiện, đếm số lượng và phân tích định lượng hình dáng vật thể là bài toán kinh điển của Thị giác Máy tính "
        "và Phân tích Xử lý Ảnh số, hiện diện từ kiểm định linh kiện công nghiệp, đếm tế bào vi sinh trên đĩa Petri "
        "cho đến phân loại nông sản tự động. Dù các mô hình học sâu hiện đại (YOLO, Mask R-CNN, SAM) ngày càng phổ "
        "biến, chuỗi xử lý ảnh nhị phân cổ điển dựa trên phân ngưỡng tự động, hình thái học toán học và gán nhãn thành "
        "phần liên thông (Connected-Component Labeling – CCL) vẫn giữ ưu thế không thể thay thế trong môi trường kiểm "
        "soát ánh sáng và hệ thống nhúng nhờ tính tất định (deterministic), không cần dữ liệu huấn luyện và hoàn toàn "
        "minh bạch về mặt toán học.",
    )
    add_body(
        doc,
        "Trong khuôn khổ học phần **Phân tích Xử lý Ảnh (MTH10317)**, việc chỉ gọi sẵn các hàm \"hộp đen\" như "
        "`cv2.threshold`, `cv2.morphologyEx` hay `cv2.connectedComponentsWithStats` thường che khuất bản chất thuật "
        "toán bên dưới. Do đó, đồ án chọn hướng tiếp cận xây dựng trọn vẹn hệ thống đếm và phân tích hình dáng **từ "
        "con số không (from scratch)** chỉ bằng Python thuần và `NumPy`, sau đó đối chiếu trực tiếp cả độ chính xác "
        "số học lẫn hiệu năng thời gian với chuẩn công nghiệp OpenCV.",
    )

    add_h2(doc, "1.2. Mục tiêu đề tài")
    add_body(
        doc,
        "Tuân thủ chặt chẽ đặc tả kiến trúc trong `RULES.md`, đồ án tách biệt hoàn toàn **lõi thuật toán tự cài đặt** "
        "(6 module trong `src/`) với **tầng đối chiếu và trực quan hóa** (`src/benchmark.py`, `scripts/`). Các mục "
        "tiêu cụ thể gồm:",
    )
    add_bullet(
        doc,
        "Cài đặt lõi thuần Python + NumPy: ",
        "Toàn bộ 6 module `io_utils.py`, `threshold.py`, `morphology.py`, `ccl.py`, `shape_analyzer.py` và `pipeline.py` "
        "chỉ dùng thư viện chuẩn Python và `numpy` (`PIL.Image` chỉ được phép đọc/ghi mảng thô trong `io_utils.py`); "
        "tuyệt đối cấm `cv2`, `scipy.ndimage` và `skimage` trong lõi.",
    )
    add_bullet(
        doc,
        "Hoàn thiện pipeline 5 giai đoạn khép kín: ",
        "Chuyển ảnh xám ITU-R BT.601 → tự động đảo cực tính nền sáng và phân ngưỡng Otsu → lọc nhiễu hình thái học "
        "(Opening + Closing) hỗ trợ 3 phần tử cấu trúc (`rect`, `cross`, `ellipse`) → gán nhãn CCL hỗ trợ 4/8-liên "
        "thông với cả Two-Pass (Union-Find) và BFS (`deque`) → trích xuất 7 đặc trưng hình học và phân loại 5 nhãn "
        "(`circle`, `square`, `rectangle`, `triangle`, `other`).",
    )
    add_bullet(
        doc,
        "Đánh giá định lượng toàn diện: ",
        "Kiểm chứng trên 10 ảnh tổng hợp 3 cấp độ khó (Easy, Medium, Hard) kèm ảnh chuẩn thực tế `coins.png`, thực "
        "hiện ablation study hình thái học, đo sai số đếm MAE, độ chính xác phân loại và phân rã thời gian từng khâu "
        "bằng `time.perf_counter()` đối chiếu OpenCV.",
    )

    add_h2(doc, "1.3. Tiêu chí nghiệm thu và kiểm chứng")
    add_body(
        doc,
        "Chất lượng hệ thống được nghiệm thu hoàn toàn tự động và tái lập thông qua 5 nhóm tiêu chí định lượng tổng "
        "hợp tại Bảng 1.1; mọi kết quả chỉ được ghi nhận khi toàn bộ bộ kiểm thử `pytest` vượt qua 100%.",
    )

    add_styled_table(
        doc,
        caption="Bảng 1.1: Tiêu chí nghiệm thu và kiểm chứng chất lượng toàn hệ thống",
        headers=["Tiêu chí nghiệm thu", "Phương pháp kiểm chứng", "Kết quả đạt được"],
        rows=[
            [
                "Tính thuần tự cài đặt (RULES.md)",
                "Kiểm tra cây cú pháp AST (ast.parse) cấm import cv2, scipy, skimage trong lõi src/",
                "Đạt tuyệt đối: 0 vi phạm import ở cả 6 module lõi",
            ],
            [
                "Kiểm thử đơn vị & tích hợp",
                "Chạy pytest trên 6 tệp tests/ gồm ma trận tính tay 5×5, 8×8, edge cases & đối chiếu OpenCV",
                "Đạt 70/70 unit tests PASS (3.08 giây)",
            ],
            [
                "Độ chính xác đếm vật thể",
                "Đo MAE và Exact Match Rate trên 11 ảnh (118 vật thể) so với ground truth & OpenCV",
                "MAE = 0.1818; Exact Match = 90.91% (10/11); khớp 100% OpenCV",
            ],
            [
                "Độ chính xác hình dáng & hình học",
                "Đánh giá 36 vật thể Synthetic Easy so với data/synthetic_metadata.csv",
                "Phân loại 100.00% (36/36); lỗi DT TB 0.168%, tâm TB 0.0063 px",
            ],
            [
                "Hiệu năng thời gian thực thi",
                "Đo trung bình 5 lượt (time.perf_counter) cho Two-Pass, BFS và OpenCV",
                "Two-Pass 53.21 ms vs BFS 85.50 ms vs OpenCV 1.07 ms (CCL chiếm 81.5%)",
            ],
        ],
        col_widths_cm=[4.0, 6.4, 5.6],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        body_font_pt=10.5,
    )


# ---------------------------------------------------------------------------
# Chapter 2: CƠ SỞ LÝ THUYẾT
# ---------------------------------------------------------------------------


def build_chapter_2(doc: Document) -> None:
    add_chapter_heading(doc, "CHƯƠNG 2: CƠ SỞ LÝ THUYẾT", page_break=True)

    # 2.1
    add_h2(doc, "2.1. Biểu diễn ảnh số và Phân ngưỡng tự động Otsu")
    add_h3(doc, "2.1.1. Chuyển ảnh xám (ITU-R BT.601) và Histogram mức xám")
    add_body(
        doc,
        "Ảnh màu RGB 24-bit kích thước H × W là mảng rời rạc I ∈ {0, ..., 255}^(H×W×3). Để phục vụ phân đoạn theo độ "
        "tương phản cường độ mà vẫn giảm 3 lần chi phí tính toán, hệ thống chuyển đổi RGB về ảnh mức xám đơn kênh G "
        "theo chuẩn độ chói **ITU-R BT.601** (phản ánh độ nhạy sinh lý của mắt người và khớp với `cv2.COLOR_RGB2GRAY`):",
    )
    add_equation(doc, "G(r, c) = clip( round( 0.299·R(r, c) + 0.587·G(r, c) + 0.114·B(r, c) ), 0, 255 )", "2.1")

    add_body(
        doc,
        "Phân bố cường độ toàn cục của ảnh mức xám với L = 256 mức rời rạc được biểu diễn bởi lược đồ mức xám h(k) và "
        "xác suất thực nghiệm p(k) (thỏa ∑_{k=0}^{255} p(k) = 1):",
    )
    add_equation(doc, "h(k) = |{ (r, c) : G(r, c) = k }|,      p(k) = h(k) / (H · W),      k ∈ {0, 1, ..., 255}", "2.2")

    add_h3(doc, "2.1.2. Thuật toán phân ngưỡng tự động Otsu")
    add_body(
        doc,
        "Thuật toán Otsu (1979) chọn tự động ngưỡng tối ưu t* ∈ {0, ..., 255} để phân hoạch mức xám thành lớp nền "
        "C₀(t) = {0..t} và lớp tiền cảnh C₁(t) = {t+1..255}. Với mỗi ứng viên t, xác suất lớp ω₀(t), ω₁(t) và mức xám "
        "trung bình lớp μ₀(t), μ₁(t) được tính (khi ω₀, ω₁ > 0):",
    )
    add_equation(doc, "ω₀(t) = ∑_{i=0}^{t} p(i),        ω₁(t) = 1 − ω₀(t)", "2.3")
    add_equation(doc, "μ₀(t) = (1/ω₀(t)) · ∑_{i=0}^{t} i·p(i),        μ₁(t) = (1/ω₁(t)) · ∑_{i=t+1}^{255} i·p(i)", "2.4")

    add_body(
        doc,
        "Do phương sai toàn ảnh σ_T² = σ_W²(t) + σ_B²(t) là hằng số, cực tiểu hóa phương sai nội lớp σ_W²(t) tương "
        "đương với **cực đại hóa phương sai liên lớp σ_B²(t)**:",
    )
    add_equation(doc, "σ_B²(t) = ω₀(t) · ω₁(t) · [ μ₀(t) − μ₁(t) ]²,        t* = argmax_{0 ≤ t < L} σ_B²(t)", "2.5")

    add_body(
        doc,
        "Bằng cách tính lược đồ h(k) trong một lượt duyệt ảnh O(H·W) và dùng hai mảng tổng tích lũy (`cumsum`) cho "
        "∑ h(i) và ∑ i·h(i) trên L = 256 mức xám, toàn bộ 256 giá trị σ_B²(t) được tính chỉ trong O(L). Do đó thuật "
        "toán đạt độ phức tạp tối ưu **O(H·W + L)** thay vì O(L²). Trên ảnh hai mức sạch có nhiều ngưỡng đồng cực đại, "
        "quy ước lấy t* nhỏ nhất (`np.argmax`) đảm bảo tương thích tuyệt đối với `cv2.THRESH_OTSU`. Ảnh nhị phân đầu "
        "ra có B(r, c) = 255 nếu G(r, c) > t* (hoặc ≤ t* khi đảo cực tính nền sáng).",
    )

    # 2.2
    add_h2(doc, "2.2. Phép toán hình thái học nhị phân (Binary Morphology)")
    add_h3(doc, "2.2.1. Phần tử cấu trúc và phép Xói mòn (Erosion), Giãn nở (Dilation)")
    add_body(
        doc,
        "Hình thái học nhị phân biểu diễn tiền cảnh ảnh như tập điểm A ⊂ Z² và biến đổi A bằng một **phần tử cấu trúc "
        "(Structuring Element – SE)** B ⊂ Z² kích thước lẻ k × k có tâm r = ⌊k/2⌋. Hệ thống hỗ trợ ba phần tử cấu trúc "
        "đối xứng: **Rect** (khối toàn 1 kích thước k×k), **Cross** (chữ thập ở hàng tâm và cột tâm), và **Ellipse** "
        "xác định bởi (y − r)² + (x − r)² ≤ r² (với k = 3 gồm 5 điểm trùng Cross; từ k ≥ 5 tạo đĩa tròn đẳng hướng). "
        "Ký hiệu B_z = {b + z | b ∈ B} là phép tịnh tiến và B̂ = {−b | b ∈ B} là phép phản xạ qua gốc tọa độ, hai phép "
        "toán sơ cấp **Xói mòn (Erosion)** và **Giãn nở (Dilation)** được định nghĩa:",
    )
    add_equation(doc, "A ⊖ B = { z ∈ Z²  |  B_z ⊆ A },        A ⊕ B = { z ∈ Z²  |  (B̂)_z ∩ A ≠ ∅ }", "2.6")

    add_body(
        doc,
        "Xói mòn thu nhỏ biên vật thể và xóa các đốm nhiễu nhỏ hơn B; Giãn nở mở rộng biên, lấp lỗ nhỏ và nối đoạn "
        "đứt gãy. Hai phép toán liên hệ qua tính đối ngẫu (A ⊖ B)^c = A^c ⊕ B̂, và với kernel đối xứng ta có B̂ = B.",
    )

    add_h3(doc, "2.2.2. Phép Mở (Opening), Phép Đóng (Closing) và Morphological Gradient")
    add_body(
        doc,
        "Kết hợp tuần tự hai phép sơ cấp tạo ra **Phép Mở (Opening)**, **Phép Đóng (Closing)** và **Morphological "
        "Gradient**, vừa khử nhiễu hiệu quả vừa bảo toàn kích thước đối tượng lớn (đồng thời thỏa tính lũy đẳng "
        "(A ∘ B) ∘ B = A ∘ B và (A • B) • B = A • B):",
    )
    add_equation(doc, "A ∘ B = (A ⊖ B) ⊕ B,      A • B = (A ⊕ B) ⊖ B,      ∇_B(A) = (A ⊕ B) \\ (A ⊖ B)", "2.7")

    add_styled_table(
        doc,
        caption="Bảng 2.1: So sánh tác dụng và đặc tính của 5 phép toán hình thái học nhị phân",
        headers=["Phép toán", "Ký hiệu", "Tác động diện tích", "Công dụng chính"],
        rows=[
            ["Xói mòn (Erosion)", "A ⊖ B", "Giảm (thu hẹp biên)", "Xóa đốm sáng nhỏ, cắt cầu nối mảnh"],
            ["Giãn nở (Dilation)", "A ⊕ B", "Tăng (mở rộng biên)", "Lấp lỗ tối nhỏ, hàn gắn biên đứt"],
            ["Phép Mở (Opening)", "(A ⊖ B) ⊕ B", "Bảo toàn vật lớn; bo góc nhọn", "Khử nhiễu muối (salt), xóa gai lồi"],
            ["Phép Đóng (Closing)", "(A ⊕ B) ⊖ B", "Bảo toàn biên ngoài; lấp lỗ", "Khử nhiễu tiêu (pepper), lấp khe hẹp"],
            ["Morph. Gradient", "(A ⊕ B) \\ (A ⊖ B)", "Chỉ giữ dải viền biên", "Trích xuất đường bao đối tượng"],
        ],
        col_widths_cm=[3.3, 2.7, 4.0, 6.0],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        body_font_pt=10.5,
    )

    # 2.3
    add_h2(doc, "2.3. Tính lân cận và Gán nhãn thành phần liên thông (CCL)")
    add_h3(doc, "2.3.1. Lân cận N₄(p), N₈(p), tính kề và thành phần liên thông")
    add_body(
        doc,
        "Với điểm ảnh p = (r, c), **lân cận 4** N₄(p) gồm 4 điểm kề cạnh ngang/dọc {(r±1, c), (r, c±1)}; **lân cận "
        "chéo** N_D(p) gồm 4 điểm kề đỉnh {(r±1, c±1)}; và **lân cận 8** là N₈(p) = N₄(p) ∪ N_D(p). Hai điểm tiền cảnh "
        "p, q được gọi là **4-kề** nếu q ∈ N₄(p), **8-kề** nếu q ∈ N₈(p), và **m-kề** nếu q ∈ N₄(p) hoặc (q ∈ N_D(p) "
        "và N₄(p) ∩ N₄(q) không chứa tiền cảnh). Quan hệ \"tồn tại đường đi số trong tiền cảnh\" là một quan hệ tương "
        "đương, phân hoạch tiền cảnh thành các **thành phần liên thông** rời nhau. Theo tôpô lưới rời rạc (Định lý "
        "đường cong Jordan), dùng 8-liên thông cho tiền cảnh (mặc định của OpenCV và dự án) đi kèm 4-liên thông cho "
        "nền giúp bảo toàn các đường biên cong hoặc chéo mảnh mà không bị vỡ vụn.",
    )

    add_h3(doc, "2.3.2. Thuật toán Two-Pass + Union-Find và thuật toán BFS (deque)")
    add_body(
        doc,
        "Để gán nhãn 1..K cho các thành phần liên thông, đồ án hiện thực hóa đồng thời hai phương pháp độc lập nhằm "
        "kiểm chứng chéo và so sánh tốc độ: **(1) Two-Pass kết hợp Union-Find** quét ảnh hai lượt tuyến tính — Pass 1 "
        "chỉ nhìn các lân cận đã duyệt (trên/trái với 4-conn; thêm trên-trái/trên-phải với 8-conn), gán nhãn tạm nhỏ "
        "nhất và ghi nhận hợp nhất bằng `Union-Find` (nén đường dẫn *Path Compression* + gộp theo gốc nhỏ nhất "
        "*Union-by-Min-Root*, độ phức tạp khấu hao O(α(N)) với α là hàm Ackermann nghịch đảo ≤ 4); Pass 2 dựng bảng "
        "tra cứu `LUT` nén nhãn liên tiếp 1..K. **(2) BFS (`collections.deque`)** lan truyền theo chiều rộng từ mỗi "
        "điểm ảnh tiền cảnh chưa thăm, trực quan và tránh tràn ngăn xếp đệ quy nhưng truy cập bộ nhớ phân tán hơn. "
        "Bảng 2.2 so sánh chi tiết hai thuật toán.",
    )

    add_styled_table(
        doc,
        caption="Bảng 2.2: So sánh thuật toán Two-Pass (Union-Find) và thuật toán BFS (deque)",
        headers=["Tiêu chí", "Two-Pass + Union-Find", "BFS Flood-Fill (deque)"],
        rows=[
            ["Số lượt duyệt", "2 lượt tuyến tính (Pass 1 gán tạm, Pass 2 LUT)", "1 lượt quét + lan truyền sóng từng vùng"],
            ["Độ phức tạp", "O(H·W·α(H·W)) ≈ O(H·W)", "O(H·W), hằng số lớn (xét 4/8 hướng mỗi pixel)"],
            ["Bộ nhớ phụ", "Mảng parent[] + LUT kích thước ≤ H·W/2", "Hàng đợi FIFO deque chứa tọa độ, tối đa O(H·W)"],
            ["Tính cục bộ cache", "Cao (duyệt tuần tự theo hàng)", "Thấp hơn (truy cập nhảy theo biên sóng)"],
            ["Vai trò trong hệ thống", "Thuật toán mặc định (nhanh hơn BFS 1.61×)", "Thuật toán đối chứng độc lập (khớp nhãn 100%)"],
        ],
        col_widths_cm=[3.4, 6.3, 6.3],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        body_font_pt=10.5,
    )

    # 2.4
    add_h2(doc, "2.4. Đặc trưng hình học và Phân loại hình dáng")
    add_body(
        doc,
        "Với mỗi thành phần liên thông Ω_k = {(r, c) | L(r, c) = k}, bảy đặc trưng hình học được trích xuất từ công "
        "thức rời rạc: Diện tích A, Tâm khối (c_x, c_y), Khung bao (x_min, y_min, w, h), Chu vi rời rạc P (tính bằng "
        "thuật toán dò biên Moore-Neighbor với trọng số bước 1 cho ngang/dọc và √2 cho chéo để tránh sai số cầu thang "
        "4/π), Tỷ lệ khung chuẩn hóa AR ≥ 1, Độ lấp đầy khung bao Extent và Độ tròn Circularity:",
    )
    add_equation(doc, "A = |Ω_k|,        c_x = (1/A)·∑ c,        c_y = (1/A)·∑ r", "2.8")
    add_equation(doc, "w = x_max − x_min + 1,        h = y_max − y_min + 1,        AR = max(w, h) / min(w, h)", "2.9")
    add_equation(doc, "P = ∑_{i=1}^{M} d_i  (d_i ∈ {1, √2}),        Extent = A / (w·h),        C = 4·π·A / P²", "2.10")

    add_body(
        doc,
        "Theo bất đẳng thức đẳng chu liên tục, C ≤ 1 và đạt cực đại 1 chỉ ở hình tròn. Trên lưới pixel rời rạc, do "
        "lượng tử hóa biên và hiệu ứng bo góc của hình thái học, hình tròn thường đạt C ≈ 0.90–0.92 (Extent ≈ 0.74–0.77), "
        "trong khi hình vuông đạt C ≈ 0.83–0.86 nhưng có Extent > 0.99. Kết hợp đồng thời bộ ba không thứ nguyên "
        "`(Extent, C, AR)` tách biệt hoàn toàn bốn hình cơ bản như tổng hợp ở Bảng 2.3.",
    )

    add_styled_table(
        doc,
        caption="Bảng 2.3: Giá trị lý thuyết các đặc trưng hình học của 4 hình cơ bản trong không gian liên tục",
        headers=["Hình dáng cơ bản", "Diện tích A", "Chu vi P", "Circularity (C)", "Extent", "AR"],
        rows=[
            ["Hình tròn (bán kính R)", "π·R²", "2π·R", "1.000", "π/4 ≈ 0.785", "1.00"],
            ["Hình vuông (cạnh a)", "a²", "4a", "π/4 ≈ 0.785", "1.000", "1.00"],
            ["Hình chữ nhật (w/h = 2)", "2h²", "6h", "2π/9 ≈ 0.698", "1.000", "2.00 (>1.2)"],
            ["Tam giác đều (cạnh a)", "a²√3 / 4", "3a", "π√3/9 ≈ 0.605", "0.500", "≈ 1.15"],
        ],
        col_widths_cm=[3.8, 2.2, 2.2, 3.0, 2.6, 2.2],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        body_font_pt=10.5,
    )


# ---------------------------------------------------------------------------
# Chapter 3: PHÂN TÍCH VÀ TIỀN XỬ LÝ DỮ LIỆU (EDA)
# ---------------------------------------------------------------------------


def build_chapter_3(doc: Document, meta_rows: list[dict[str, str]]) -> None:
    add_chapter_heading(doc, "CHƯƠNG 3: PHÂN TÍCH VÀ TIỀN XỬ LÝ DỮ LIỆU (EDA)", page_break=True)

    add_h2(doc, "3.1. Thống kê so sánh các tập dữ liệu thực nghiệm")
    add_body(
        doc,
        "Để đánh giá khách quan cả độ chính xác hình học mức điểm ảnh lẫn khả năng chống chịu điều kiện ánh sáng thực, "
        "đồ án kết hợp **10 ảnh tổng hợp (Synthetic)** kích thước 512×512 sinh tất định (`SEED = 42`) với **1 ảnh "
        "chuẩn thực tế** `coins.png` (`skimage.data.coins()`, 384×303), tổng cộng **11 ảnh gồm 118 vật thể** "
        "(quản lý tại `data/ground_truth.csv`). Ảnh tổng hợp cho phép có ground-truth tuyệt đối (diện tích, trọng tâm, "
        "nhãn hình dáng) và cô lập riêng từng loại nhiễu (Gaussian, Salt & Pepper, đốm nhiễu, vật thể dính nhau); "
        "trong khi `coins.png` kiểm thử tính tổng quát hóa dưới chiếu sáng xiên không đều và bóng đổ phức tạp (Bảng 3.1).",
    )

    add_styled_table(
        doc,
        caption="Bảng 3.1: Thống kê so sánh các nhóm dữ liệu thực nghiệm trong dự án",
        headers=["Nhóm dữ liệu", "Số ảnh", "Kích thước", "Vật thể", "Đặc trưng nhiễu / Thử thách chính"],
        rows=[
            ["Synthetic Easy (01–04)", "4", "512×512", "36", "Nền tối (~20), vật sáng (~230), tách rời ≥ 16 px, không nhiễu"],
            ["Synthetic Medium (01–03)", "3", "512×512", "27", "Gaussian σ=18; Salt & Pepper p=0.02; tổ hợp σ=12 + S&P 0.015"],
            ["Synthetic Hard (01–03)", "3", "512×512", "31", "Đa tỷ lệ (0.55–1.35) + 20–25 đốm 1–2 px; 2 cặp hình tròn dính nhau"],
            ["Standard Real (coins.png)", "1", "384×303", "24", "Chiếu sáng không đều góc trên-trái, bóng đổ, họa tiết nổi tối trên xu"],
            ["Tổng cộng toàn tập", "11", "512² & 384×303", "118", "Đa dạng từ lý tưởng đến nhiễu nặng, vật thể dính và ảnh thực"],
        ],
        col_widths_cm=[3.6, 1.3, 2.2, 1.5, 7.4],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
        body_font_pt=10.2,
    )

    add_h2(doc, "3.2. Phân tích phân bố đặc trưng đối tượng và thiết lập ngưỡng min_area")
    add_body(
        doc,
        "Sau bước CCL, các đốm bụi hoặc mảnh nhiễu nền lớn hơn kernel 3×3 vẫn có thể tồn tại thành thành phần độc lập. "
        "Để thiết lập ngưỡng lọc diện tích tối thiểu `min_area` dựa trên cơ sở thống kê thay vì chọn cảm tính, Bảng 3.2 "
        "tổng hợp phân bố diện tích của toàn bộ 36 vật thể từ `data/synthetic_metadata.csv`.",
    )

    by_shape: dict[str, list[int]] = {}
    all_areas: list[int] = []
    for r in meta_rows:
        st = r["shape_type"]
        a = int(r["approx_area"])
        by_shape.setdefault(st, []).append(a)
        all_areas.append(a)

    shape_vn = {
        "circle": "Hình tròn (circle)",
        "square": "Hình vuông (square)",
        "rectangle": "Hình chữ nhật (rectangle)",
        "triangle": "Hình tam giác (triangle)",
    }
    eda_rows: list[list[str]] = []
    for key in ("circle", "square", "rectangle", "triangle"):
        vals = by_shape.get(key, [])
        if vals:
            eda_rows.append(
                [shape_vn[key], str(len(vals)), f"{min(vals):,}", f"{sum(vals)/len(vals):,.1f}", f"{max(vals):,}"]
            )
    overall_mean = sum(all_areas) / len(all_areas)
    eda_rows.append(
        ["Tổng hợp 4 loại hình", str(len(all_areas)), f"{min(all_areas):,}", f"{overall_mean:,.1f}", f"{max(all_areas):,}"]
    )

    add_styled_table(
        doc,
        caption="Bảng 3.2: Phân bố diện tích 36 vật thể Synthetic Easy theo loại hình dáng (data/synthetic_metadata.csv)",
        headers=["Loại hình dáng", "Số lượng", "Nhỏ nhất (px)", "Trung bình (px)", "Lớn nhất (px)"],
        rows=eda_rows,
        col_widths_cm=[4.8, 2.0, 3.0, 3.2, 3.0],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        body_font_pt=10.5,
    )

    add_body(
        doc,
        f"Kết quả EDA cho thấy khoảng cách diện tích giữa vật thể thật và nhiễu vụn rất rõ rệt: trên tập Easy, diện "
        f"tích vật thể nằm trong khoảng **[{min(all_areas):,}, {max(all_areas):,}] px** (trung bình {overall_mean:,.1f} px); "
        "trên tập Hard khi thu nhỏ tỷ lệ `scale = 0.55`, vật thể nhỏ nhất vẫn đạt ≥ **196 px**; còn trên `coins.png`, "
        "đồng xu nhỏ nhất vượt quá **1,000 px**. Ngược lại, các đốm nhiễu bán kính 1–2 px trong `synth_hard_01`/`03` "
        "chỉ có diện tích **5–13 px** (lớn hơn kernel 3×3 nên thoát qua Opening) và 3 mẩu vụn nền trên `coins.png` đều "
        "dưới 20 px. Do đó, thiết lập **`min_area = 20`** tạo ra ranh giới an toàn loại bỏ 100% nhiễu vụn đồng thời "
        "giữ biên dự phòng gấp ~10 lần so với vật thể thật nhỏ nhất.",
    )

    add_h2(doc, "3.3. Các bước tiền xử lý và lọc nhiễu")
    add_body(
        doc,
        "Pipeline áp dụng hai bước tiền xử lý tự động trước khi chạy CCL: **(1) Tự động nhận diện và đảo cực tính nền "
        "sáng**: khi `invert=None`, hệ thống kiểm tra `gray.mean() > 127.0`; nếu đúng (ảnh nền sáng vật tối), quy tắc "
        "nhị phân hóa được đảo thành `gray <= T` để vật thể luôn mang giá trị `255` (trên cả 11 ảnh hiện tại có mức "
        "xám trung bình 31.5–96.9 nên `inverted = False`, nhưng chế độ đảo đã được kiểm thử đầy đủ trên ảnh đảo `255 - img`). "
        "**(2) Chuỗi lọc hình thái học `Opening -> Closing` với kernel `ellipse 3×3`**: phép Mở xóa sạch nhiễu muối "
        "rời rạc và gai biên, phép Đóng nối tiếp lấp kín lỗ tiêu bên trong vật thể. Kernel `ellipse 3×3` được chọn thay "
        "vì 5×5 nhằm tránh làm dính các đồng xu sát nhau và hạn chế tối đa méo biên hình học. Bảng 3.3 minh chứng hiệu "
        "quả cộng hưởng giữa hình thái học và `min_area = 20` trên cả 11 ảnh.",
    )

    preproc_rows = [
        ["synth_easy_01..04", "31.5–37.4", "20", "6/8/10/12", "6/8/10/12", "6/8/10/12", "6/8/10/12", "6/8/10/12"],
        ["synth_medium_01.png", "39.2", "112", "8", "8", "8", "8", "8"],
        ["synth_medium_02.png", "41.9", "22", "9", "2,319", "9", "9", "9"],
        ["synth_medium_03.png", "37.2", "74", "10", "1,761", "10", "10", "10"],
        ["synth_hard_01.png", "38.5", "20", "10", "35", "10", "35", "10"],
        ["synth_hard_02.png", "38.4", "20", "10", "8", "8", "8", "8"],
        ["synth_hard_03.png", "41.4", "93", "11", "31", "11", "31", "11"],
        ["coins.png", "96.9", "107", "24", "96", "26", "27", "24"],
    ]
    add_styled_table(
        doc,
        caption="Bảng 3.3: So sánh số thành phần liên thông trước và sau lọc hình thái học & min_area trên 11 ảnh",
        headers=["Tên ảnh", "TB xám", "Otsu T", "Thực tế", "Raw (min=1)", "NoMorph (20)", "Morph (1)", "Morph+20"],
        rows=preproc_rows,
        col_widths_cm=[3.5, 1.7, 1.3, 1.6, 2.0, 2.0, 1.9, 2.0],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        body_font_pt=9.8,
        header_font_pt=10.2,
    )

    add_body(
        doc,
        "Bảng 3.3 khẳng định vai trò bổ trợ chặt chẽ: trên `synth_medium_02`/`03`, riêng chuỗi `Opening -> Closing` "
        "triệt tiêu tới **2,310** và **1,751** đốm nhiễu Muối-Tiêu (kể cả ở `min_area = 1`); trên `synth_hard_01`/`03`, "
        "`min_area = 20` loại sạch 25 và 20 đốm nhiễu bán kính 2 px; đặc biệt trên `coins.png`, ảnh thô có 96 vùng, "
        "thiếu Morphology còn 26, thiếu `min_area` còn 27, và chỉ khi kết hợp cả hai mới đạt đúng **24/24 đồng xu**.",
    )


# ---------------------------------------------------------------------------
# Chapter 4: THIẾT KẾ VÀ KIẾN TRÚC HỆ THỐNG
# ---------------------------------------------------------------------------


def build_chapter_4(doc: Document) -> None:
    add_chapter_heading(doc, "CHƯƠNG 4: THIẾT KẾ VÀ KIẾN TRÚC HỆ THỐNG", page_break=True)

    # 4.1
    add_h2(doc, "4.1. Tổng quan kiến trúc module")
    add_body(
        doc,
        "Hệ thống áp dụng kiến trúc phân tách module rõ ràng theo từng giai đoạn xử lý, đảm bảo mỗi tệp trong `src/` "
        "thực hiện một nhiệm vụ chuyên biệt, có đầy đủ type hints, xử lý trường hợp biên tường minh và tuân thủ tuyệt "
        "đối ranh giới thư viện của `RULES.md` (Bảng 4.1).",
    )

    add_styled_table(
        doc,
        caption="Bảng 4.1: Tổ chức kiến trúc toàn bộ module, kịch bản và thư mục dự án",
        headers=["Thành phần", "Chức năng chính", "Thư viện sử dụng"],
        rows=[
            ["src/io_utils.py", "Đọc/ghi ảnh RGB uint8, chuyển ảnh xám ITU-R BT.601 thủ công", "PIL (I/O), NumPy"],
            ["src/threshold.py", "Histogram 256 mức, phân ngưỡng Otsu tự động, nhị phân hóa", "stdlib, NumPy"],
            ["src/morphology.py", "Tạo kernel (rect/cross/ellipse), 5 toán tử hình thái học nhị phân", "stdlib, NumPy"],
            ["src/ccl.py", "Lớp UnionFind (Path Compression), CCL Two-Pass và BFS (4/8-conn)", "collections, NumPy"],
            ["src/shape_analyzer.py", "Dò biên Moore-Neighbor, trích xuất 7 đặc trưng, phân loại 5 nhãn", "math, NumPy"],
            ["src/pipeline.py", "Điều phối 5 giai đoạn, auto-invert nền sáng, đo thời gian từng bước", "Core src/*, NumPy"],
            ["src/benchmark.py", "Pipeline OpenCV đối chiếu, chạy nhiều lượt, tính Area/Centroid MAE", "OpenCV, NumPy"],
            ["scripts/*.py", "generate_synthetic.py, run_experiments.py (CSV + 7 hình), build_report.py", "cv2, skimage, mpl, docx"],
            ["tests/ (6 tệp)", "70 unit/integration tests, ma trận 5×5 & 8×8, AST import guard", "pytest, OpenCV"],
            ["data/ & outputs/", "Tập ảnh chuẩn, ground_truth.csv, 3 bảng CSV, 7 hình 300 DPI, báo cáo", "PNG, CSV, DOCX"],
        ],
        col_widths_cm=[3.8, 8.6, 3.6],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        body_font_pt=9.8,
    )

    add_h3(doc, "4.1.1. Module src/io_utils.py & scripts/generate_synthetic.py")
    add_body(
        doc,
        "`src/io_utils.py` cung cấp `load_image()`, `to_grayscale()` (tính BT.601 trên `float64`, hỗ trợ ảnh 2D, 1/3/4 "
        "kênh) và `save_image()`. `scripts/generate_synthetic.py` dùng `np.random.default_rng(42)` đặt các hình học "
        "không giao nhau (khoảng cách ≥ 16 px nhờ mặt nạ giãn nở `occupied_dilated`), ghi metadata chuẩn vào "
        "`data/synthetic_metadata.csv` và bổ sung các kịch bản nhiễu cùng ảnh `coins.png`.",
    )

    add_h3(doc, "4.1.2. Module src/threshold.py & src/morphology.py")
    add_body(
        doc,
        "`src/threshold.py` đóng gói `compute_histogram()`, `otsu_threshold()` và `binarize()`, bảo đảm đầu ra thuộc "
        "`{0, 255}`. `src/morphology.py` cài đặt `make_structuring_element()`, `erode()`, `dilate()`, `opening()`, "
        "`closing()` và `morphological_gradient()` với zero-padding biên ảnh (khớp `cv2.BORDER_CONSTANT, borderValue=0`).",
    )

    add_h3(doc, "4.1.3. Module src/ccl.py & src/shape_analyzer.py")
    add_body(
        doc,
        "`src/ccl.py` triển khai lớp `UnionFind` cùng `ccl_two_pass()` và `ccl_bfs()`, đều trả về `(labels, num_objects)` "
        "với `labels` kiểu `int32` đánh số liên tiếp `1..K` theo thứ tự raster-scan. `src/shape_analyzer.py` nhận bản đồ "
        "nhãn, lọc theo `min_area`, tính chu vi bằng `extract_boundary_perimeter()` và gán nhãn hình bằng `classify_shape()`.",
    )

    add_h3(doc, "4.1.4. Module src/pipeline.py & src/benchmark.py")
    add_body(
        doc,
        "`src/pipeline.py` hợp nhất toàn bộ lõi qua `run_pipeline()`, linh hoạt bật/tắt `morph_ops`, chọn `connectivity` "
        "và `ccl_method`. `src/benchmark.py` là module duy nhất trong `src/` dùng `cv2`, triển khai `run_opencv_baseline()` "
        "cùng `compare_single_image()` để so sánh tốc độ nhiều lượt và sai số hình học giữa Scratch và OpenCV.",
    )

    add_h3(doc, "4.1.5. Luồng dữ liệu tổng quan 6 giai đoạn")
    add_code_box(
        doc,
        "Lưu đồ dữ liệu 6 giai đoạn (Dataflow Architecture):",
        """[0. I/O]        load_image(path)               --> RGB uint8 (H, W, 3)
[1. Grayscale]  to_grayscale(img) [BT.601]     --> gray uint8 (H, W) in [0, 255]
[2. Threshold]  auto-polarity + Otsu binarize  --> binary uint8 (H, W) in {0, 255}, T: int
[3. Morphology] opening(ell,3)->closing(ell,3) --> cleaned uint8 (H, W) in {0, 255}
[4. CCL]        ccl_two_pass / ccl_bfs (4|8c)  --> labels int32 (H, W) in {0..K}
[5. Shapes]     analyze_shapes(labels, min=20) --> count: int, objects: list[dict]""",
    )

    # 4.2
    add_h2(doc, "4.2. Chi tiết cài đặt Phân ngưỡng Otsu và Hình thái học")
    add_body(
        doc,
        "Trong `src/threshold.py`, Otsu được vector hóa bằng `np.bincount` và `np.cumsum`, sử dụng mặt nạ "
        "`valid = (w0_counts > 0.0) & (w1_counts > 0.0)` để tránh chia cho 0 trên ảnh đồng nhất hoặc rỗng (trả an toàn `0`). "
        "Trong `src/morphology.py`, thay vì vòng lặp pixel O(H·W) chậm hoặc cấp phát tensor 4D như `sliding_window_view`, "
        "hệ thống sử dụng **lát cắt dịch chuyển (shifted slices)** trên mảng đệm zero-padding, chỉ duyệt đúng các điểm "
        "khác 0 của kernel (`np.argwhere(k_bool)` — 5 điểm cho `ellipse 3×3`, 9 điểm cho `rect 3×3`) và áp phép bit "
        "`&=` (Erosion) hoặc `|=` trên kernel phản xạ `k_bool[::-1, ::-1]` (Dilation), giúp cả chuỗi Opening+Closing "
        "trên ảnh 512×512 chạy chỉ ~1.6 ms.",
    )
    add_code_box(
        doc,
        "Trích đoạn mã 4.1: Lõi Otsu (src/threshold.py) và Erosion/Dilation (src/morphology.py)",
        """# Otsu vectorized between-class variance (src/threshold.py)
w0_cnt = np.cumsum(hist);  w1_cnt = total_pixels - w0_cnt
sum0 = np.cumsum(hist * bins);  sum1 = sum0[-1] - sum0
valid = (w0_cnt > 0.0) & (w1_cnt > 0.0)
w0, w1 = w0_cnt[valid] / total_pixels, w1_cnt[valid] / total_pixels
mu0, mu1 = sum0[valid] / w0_cnt[valid], sum1[valid] / w1_cnt[valid]
sigma_b2[valid] = w0 * w1 * (mu0 - mu1) ** 2

# Shifted-slice Erosion & Dilation with zero-padding (src/morphology.py)
padded = np.zeros((h + 2 * pad_y, w + 2 * pad_x), dtype=bool)
padded[pad_y : pad_y + h, pad_x : pad_x + w] = fg
for ky, kx in np.argwhere(k_bool):            # Erosion
    out &= padded[ky : ky + h, kx : kx + w]
for ky, kx in np.argwhere(k_bool[::-1,::-1]): # Dilation (reflected B)
    out |= padded[ky : ky + h, kx : kx + w]""",
    )

    add_body(
        doc,
        "**Ví dụ tính tay trên ma trận nhị phân 5×5** (đã kiểm chứng khớp 100% trong `tests/test_morphology.py`) với "
        "kernel `rect 3×3` và zero-padding ngoài biên minh họa tác dụng khử nhiễu trắng 1 px của Opening và lấp lỗ đen "
        "1 px của Closing:",
    )
    add_code_box(
        doc,
        "Ví dụ 4.1: Tính tay Erosion, Dilation, Opening và Closing trên lưới 5×5 (B = rect 3×3)",
        """(a) EROSION (A ⊖ B): chỉ tâm sống     (b) DILATION (A ⊕ B): tâm nở 3×3
 0 0 0 0 0       0 0 0 0 0             0 0 0 0 0       0 0 0 0 0
 0 1 1 1 0       0 0 0 0 0             0 0 0 0 0       0 1 1 1 0
 0 1 1 1 0  ==>  0 0 1 0 0             0 0 1 0 0  ==>  0 1 1 1 0
 0 1 1 1 0       0 0 0 0 0             0 0 0 0 0       0 1 1 1 0
 0 0 0 0 0       0 0 0 0 0             0 0 0 0 0       0 0 0 0 0

(c) OPENING = (A ⊖ B) ⊕ B: xóa đốm (0,0), bảo toàn khối 3×3
 Input A_3           Sau Erosion         Sau Dilation (Opening)
 1 0 0 0 0           0 0 0 0 0           0 0 0 0 0
 0 0 0 0 0           0 0 0 0 0           0 0 0 0 0
 0 0 1 1 1    ==>    0 0 0 0 0    ==>    0 0 1 1 1
 0 0 1 1 1           0 0 0 1 0           0 0 1 1 1
 0 0 1 1 1           0 0 0 0 0           0 0 1 1 1

(d) CLOSING = (A ⊕ B) ⊖ B: lấp lỗ đen (2,2) trong khối 3×3 (zero-pad)
 Input A_4           Sau Dilation        Sau Erosion (Closing)
 0 0 0 0 0           1 1 1 1 1           0 0 0 0 0
 0 1 1 1 0           1 1 1 1 1           0 1 1 1 0
 0 1 0 1 0    ==>    1 1 1 1 1    ==>    0 1 1 1 0
 0 1 1 1 0           1 1 1 1 1           0 1 1 1 0
 0 0 0 0 0           1 1 1 1 1           0 0 0 0 0""",
    )

    # 4.3
    add_h2(doc, "4.3. Chi tiết cài đặt Gán nhãn thành phần liên thông (src/ccl.py)")
    add_body(
        doc,
        "Lớp `UnionFind` trong `src/ccl.py` cài đặt `find()` dạng lặp nén đường dẫn (tránh lỗi đệ quy) và `union()` "
        "theo quy tắc **union-by-min-root** (gốc nhỏ hơn làm cha) để bảo toàn thứ tự khám phá raster-scan. Ở Pass 1, "
        "mảng nhị phân được chuyển sang `fg.tolist()` để tránh chi phí đóng gói scalar NumPy; mặt nạ 4-conn kiểm tra "
        "2 lân cận `(top, left)` còn 8-conn kiểm tra 4 lân cận `(tl, top, tr, left)`. Sang Pass 2, hệ thống lập bảng "
        "tra cứu 1D `lut` quy các gốc tương đương về `1..K` rồi ánh xạ toàn ảnh bằng một phép chỉ mục vector hóa "
        "`labels = lut[provisional_arr]`.",
    )
    add_code_box(
        doc,
        "Trích đoạn mã 4.2: Union-Find nén đường dẫn và chuẩn hóa nhãn Pass 2 trong src/ccl.py",
        """def find(self, x: int) -> int:
    parent = self.parent
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:           # Iterative path compression
        parent[x], x = root, parent[x]
    return root

# Pass 2: Compact roots -> consecutive IDs (1..K) & remap via LUT
lut = np.zeros(max_provisional + 1, dtype=np.int32)
root_to_id, num_objects = {}, 0
for lbl in range(1, max_provisional + 1):
    root = uf.find(lbl)
    if root not in root_to_id:
        num_objects += 1
        root_to_id[root] = num_objects
    lut[lbl] = root_to_id[root]
labels = lut[np.asarray(provisional, dtype=np.int32)]""",
    )

    add_body(
        doc,
        "**Ví dụ tính tay trên ma trận nhị phân 8×8** (khớp chính xác Hình 4.1) thể hiện cơ chế hợp nhất nhãn trên "
        "vật thể hình chữ U ở hàng 4–6 và sự khác biệt giữa 4-conn (10 thành phần) với 8-conn (6 thành phần):",
    )
    add_code_box(
        doc,
        "Ví dụ 4.2: Mô phỏng Pass 1 -> Union-Find -> Pass 2 trên lưới 8×8 (4-conn vs 8-conn)",
        """Đầu vào (8×8):        Pass 1 (4-conn, tạm):      Pass 2 (4-conn, 10 TP):
0 1 1 0 0 0 1 0       0 1 1 0 0  0  2  0         0 1 1 0 0 0 2  0
0 1 0 0 0 1 0 0       0 1 0 0 0  3  0  0         0 1 0 0 0 3 0  0
0 0 1 0 1 0 0 0       0 0 4 0 5  0  0  0         0 0 4 0 5 0 0  0
0 0 0 0 0 0 1 1  ==>  0 0 0 0 0  0  6  6   ==>   0 0 0 0 0 0 6  6
1 0 1 0 0 0 1 0       7 0 8 0 0  0  6  0  u(7,8) 7 0 7 0 0 0 6  0
1 0 1 0 0 1 0 0       7 0 8 0 0  9  0  0  9->8   7 0 7 0 0 8 0  0
1 1 1 0 0 0 0 0       7 7 7 0 0  0  0  0  10->9  7 7 7 0 0 0 0  0
0 0 0 0 1 1 0 1       0 0 0 0 10 10 0 11  11->10 0 0 0 0 9 9 0 10

* Chữ U (hàng 4–6, cột 0–2): (4,0)=7 và (4,2)=8 tách nhau ở Pass 1;
  tại (6,2) gặp top=8, left=7 => gán 7 và gọi union(7, 8) -> root=7.
* Ở 8-conn: (2,2) nối chéo vào (1,1); chuỗi (0,6)-(1,5)-(2,4) gộp
  thành 1 TP; (5,5) nối chéo (4,6) => giảm từ 10 xuống 6 thành phần.""",
    )
    add_figure(
        doc,
        "fig4_connectivity_4_vs_8.png",
        "Hình 4.1: So sánh kết quả gán nhãn thành phần liên thông 4-liên thông (10 thành phần) và 8-liên thông (6 thành phần) trên lưới nhị phân 8×8",
        width_cm=15.0,
    )

    # 4.4
    add_h2(doc, "4.4. Chi tiết cài đặt Trích xuất đặc trưng và Phân loại hình dáng (src/shape_analyzer.py)")
    add_body(
        doc,
        "Để tránh quét toàn ảnh O(K·H·W) cho K vật thể, `analyze_shapes()` gọi `np.nonzero(labels > 0)` một lần duy "
        "nhất, gom nhóm tọa độ theo nhãn bằng `np.argsort(..., kind='stable')` + `np.unique(..., return_index=True, "
        "return_counts=True)` và cắt sát mặt nạ cục bộ `(h, w)` cho từng đối tượng đạt `area >= min_area`. Chu vi được "
        "đo bằng thuật toán **dò biên Moore-Neighbor** trên lưới cục bộ đệm viền 1 px `False`, quay thuận chiều kim "
        "đồng hồ qua 8 hướng lân cận (từ Tây), cộng `1.0` cho bước ngang/dọc và `√2` cho bước chéo, cập nhật hướng quay "
        "lui `back_dir = (d + 6) & 7` (chẵn) hoặc `(d + 5) & 7` (lẻ) và dừng theo **tiêu chí Jacob** (quay lại `start` "
        "cùng cung đầu tiên `start -> first_next`). Điểm ảnh đơn (`area == 1`) trả về `4.0`, và trường hợp biên suy "
        "biến dùng nhánh dự phòng `_exposed_edge_perimeter()`. Hàm `classify_shape()` phân loại tất định thành 5 nhãn "
        "theo thứ tự ưu tiên ở Bảng 4.2.",
    )

    add_styled_table(
        doc,
        caption="Bảng 4.2: Bộ luật quyết định phân loại 5 nhãn hình dáng trong classify_shape()",
        headers=["Ưu tiên", "Nhãn hình dáng", "Điều kiện hình học", "Cơ sở hiệu chỉnh rời rạc"],
        rows=[
            ["1", "square", "extent ≥ 0.87  và  AR ≤ 1.20", "Hình vuông song song trục có extent ≈ 0.997–1.00, AR ≈ 1.0"],
            ["2", "rectangle", "extent ≥ 0.87  và  AR > 1.20", "Lấp đầy khung bao cao (≥ 0.87) nhưng thuôn dài (AR > 1.2)"],
            ["3", "circle", "0.70 ≤ extent < 0.87, C ≥ 0.78, AR ≤ 1.25", "Hình tròn rời rạc có extent ≈ 0.74–0.78, C ≈ 0.90; nới cho xu thực"],
            ["4", "triangle", "0.38 ≤ extent ≤ 0.65, 0.42 ≤ C ≤ 0.72, AR ≤ 2.20", "Tam giác có extent ≈ 0.50–0.54, C ≈ 0.52–0.62"],
            ["5", "other", "Các trường hợp còn lại hoặc giá trị ≤ 0 / NaN", "Vật méo, dính biên, bóng đổ nặng hoặc hình bất quy tắc"],
        ],
        col_widths_cm=[1.5, 2.3, 5.8, 6.4],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        body_font_pt=10.0,
    )

    # 4.5
    add_h2(doc, "4.5. Pipeline tổng hợp và Bộ đo hiệu năng (src/pipeline.py, src/benchmark.py)")
    add_body(
        doc,
        "`run_pipeline()` thực thi tuần tự 5 giai đoạn và đo thời gian tường đồng hồ có độ phân giải cao bằng "
        "`time.perf_counter()` cho từng khâu (`grayscale`, `threshold`, `morphology`, `ccl`, `shape_analysis`, `total`), "
        "trả về từ điển chứa đầy đủ ảnh trung gian và danh sách đối tượng. Để so sánh công bằng với OpenCV, "
        "`run_opencv_baseline()` dùng đúng cấu hình tương đương (`cv2.cvtColor`, `cv2.threshold` + `THRESH_OTSU`, "
        "`cv2.morphologyEx` với `BORDER_CONSTANT=0`, `cv2.connectedComponentsWithStats`). Hàm `compare_single_image()` "
        "lặp chạy `runs` lượt cho cả Scratch Two-Pass, Scratch BFS và OpenCV, đồng thời dùng thuật toán ghép cặp tham "
        "lam theo khoảng cách tâm gần nhất (`_match_objects_mae`) để tính chính xác Area MAE và Centroid MAE.",
    )

    # 4.6
    add_h2(doc, "4.6. Chiến lược kiểm thử tự động (tests/)")
    add_body(
        doc,
        "Bộ kiểm thử tự động `pytest` gồm **70 bài test** trên 6 tệp (Bảng 4.3), đạt **70/70 PASS** trong 3.08 giây, "
        "bao phủ ba lớp bảo vệ: (1) khớp kết quả tính tay trên ma trận 5×5 và 8×8; (2) tương đương số học với OpenCV "
        "(khớp ngưỡng Otsu, khớp pixel hình thái học, song ánh phân hoạch nhãn `_assert_same_partition`, `area_mae == 0.0`, "
        "`centroid_mae < 10⁻⁶`); và (3) **AST Import Guard** (`ast.parse`) bảo đảm lõi `src/` không bao giờ import "
        "`cv2`, `scipy` hay `skimage`.",
    )

    add_styled_table(
        doc,
        caption="Bảng 4.3: Tổng hợp 70 bài kiểm thử tự động theo 6 tệp kiểm thử trong thư mục tests/",
        headers=["Tệp kiểm thử", "Số test", "Nội dung kiểm chứng chính", "Kết quả"],
        rows=[
            ["test_io_utils.py", "8", "I/O RGB uint8, chuyển xám BT.601, xử lý 2D/RGBA, lỗi đầu vào", "8/8 PASS"],
            ["test_threshold.py", "12", "Histogram, ảnh đồng nhất không chia 0, Otsu khớp OpenCV trên dataset", "12/12 PASS"],
            ["test_morphology.py", "17", "3 dạng kernel, ma trận tính tay 5×5 (5 phép toán), khớp pixel OpenCV", "17/17 PASS"],
            ["test_ccl.py", "14", "Union-Find, ma trận 5×5 & 8×8 (4c/8c), Two-Pass = BFS = OpenCV, AST guard", "14/14 PASS"],
            ["test_shapes.py", "7", "Moore-Neighbor (1 px, đường thẳng, 4 hình), luật phân loại, AST guard", "7/7 PASS"],
            ["test_pipeline.py", "12", "Schema, auto-invert nền sáng, ablation S&P, coins=24, benchmark, AST guard", "12/12 PASS"],
            ["Tổng cộng", "70", "Bao phủ 100% lõi thuật toán, trường hợp biên và ràng buộc RULES.md", "70/70 PASS"],
        ],
        col_widths_cm=[3.6, 1.5, 8.5, 2.4],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
        body_font_pt=10.0,
    )


# ---------------------------------------------------------------------------
# Chapter 5: THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ
# ---------------------------------------------------------------------------


def build_chapter_5(
    doc: Document,
    dataset_rows: list[dict[str, str]],
    bench_rows: list[dict[str, str]],
    shape_rows: list[dict[str, str]],
) -> None:
    add_chapter_heading(doc, "CHƯƠNG 5: THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ", page_break=True)

    # 5.1
    add_h2(doc, "5.1. Cấu hình tham số thực nghiệm")
    add_body(
        doc,
        "Toàn bộ thực nghiệm được tái lập tự động qua `scripts/run_experiments.py` trên một bộ tham số chuẩn cố định "
        "cho cả 11 ảnh (không tinh chỉnh riêng lẻ từng ảnh). Mỗi phương án chạy `runs = 5` lượt liên tiếp để lấy thời "
        "gian trung bình ổn định (Bảng 5.1).",
    )

    add_styled_table(
        doc,
        caption="Bảng 5.1: Cấu hình tham số thực nghiệm chuẩn và môi trường triển khai",
        headers=["Tham số / Hạng mục", "Giá trị cấu hình", "Ý nghĩa và vai trò"],
        rows=[
            ["connectivity", "8 (đối chiếu 4)", "Chuẩn lân cận mặc định của CCL; so sánh thêm 4-conn"],
            ["morph_ops", '[("opening","ellipse",3), ("closing","ellipse",3)]', "Chuỗi lọc nhiễu chuẩn (ablation với [])"],
            ["min_area", "20 pixel", "Ngưỡng diện tích tối thiểu dựa trên EDA Chương 3"],
            ["thresh / invert", "None / None (Tự động)", "Ngưỡng Otsu và tự động đảo khi gray.mean() > 127"],
            ["ccl_method / runs", '"two_pass", "bfs" / 5 lượt', "Đo trung bình wall-clock qua 5 lượt mỗi ảnh"],
            ["Môi trường thực thi", "macOS 26.6 (arm64), Python 3.9.6, NumPy 2.0.2, OpenCV 5.1.0", "Lõi src/ thuần Python+NumPy; OpenCV 5.1.0 chỉ để benchmark"],
        ],
        col_widths_cm=[3.6, 5.8, 6.6],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        body_font_pt=10.2,
    )

    # 5.2
    add_h2(doc, "5.2. Kết quả đánh giá hiệu năng")

    # 5.2.1
    add_h3(doc, "5.2.1. So sánh các cấu hình pipeline")
    add_body(
        doc,
        "Bảng 5.2 trình bày kết quả đếm vật thể chi tiết trích trực tiếp từ `outputs/tables/dataset_results.csv` cho "
        "bốn cấu hình: không hình thái học (`No Morph`), Scratch chuẩn 8-conn, Scratch 4-conn và OpenCV Baseline.",
    )

    ds_table_rows: list[list[str]] = []
    for r in dataset_rows:
        ds_table_rows.append(
            [
                Path(r["filename"]).name,
                r["difficulty"],
                r["true_count"],
                r["scratch_no_morph_count"],
                r["scratch_morph_8conn_count"],
                r["scratch_morph_4conn_count"],
                r["opencv_count"],
                r["abs_error_scratch"],
                r["shape_breakdown"].replace("; ", ", "),
            ]
        )
    ds_table_rows.append(
        ["Tổng / TB (11 ảnh)", "—", "118", "0.36", "0.1818", "0.1818", "0.1818", "90.9%", "MAE đếm & 10/11 ảnh khớp"]
    )

    add_styled_table(
        doc,
        caption="Bảng 5.2: Kết quả đếm vật thể chi tiết trên toàn bộ 11 ảnh thực nghiệm (outputs/tables/dataset_results.csv)",
        headers=["Tệp ảnh", "Độ khó", "Thực", "No\nMorph", "Scr\n8-c", "Scr\n4-c", "OpenCV", "|Lỗi|", "Phân bố hình (8-conn)"],
        rows=ds_table_rows,
        col_widths_cm=[3.6, 1.3, 1.15, 1.4, 1.25, 1.25, 1.5, 1.15, 3.4],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
        body_font_pt=8.8,
        header_font_pt=9.4,
        cell_pad_v=38,
    )

    add_body(
        doc,
        "Kết quả Bảng 5.2 khẳng định: **(1) Khớp tuyệt đối 100% với OpenCV** trên cả 11/11 ảnh (`MAE = 0.1818`, "
        "`Exact Match Rate = 90.91%`, tức 10/11 ảnh sai số 0; `area_mae = 0.0` và `centroid_mae < 10⁻⁶ px`); **(2) Vai "
        "trò quyết định của Hình thái học**: trên `coins.png`, tắt Morphology gây đếm dư `26` thay vì `24` (giảm MAE "
        "toàn tập một nửa từ 0.3636 xuống 0.1818), còn trên ảnh nhiễu Muối-Tiêu `synth_medium_02.png` (Hình 5.1), "
        "Opening + Closing quét sạch từ **2,319** thành phần thô về đúng **9** vật thể sạch; **(3) Hội tụ 4-conn và "
        "8-conn**: sau lọc hình thái học, cả hai chuẩn lân cận cho kết quả đếm giống hệt nhau trên toàn tập.",
    )

    add_figure(
        doc,
        "fig3_morphology_ablation.png",
        "Hình 5.1: Thực nghiệm loại bỏ (Ablation Study) phép toán hình thái học trên ảnh nhiễu Muối-Tiêu synth_medium_02.png (2,319 thành phần thô -> 9 vật thể sạch)",
        width_cm=11.8,
    )

    # 5.2.2
    add_h3(doc, "5.2.2. Đánh giá phân loại hình dáng và Hiệu năng thời gian")
    add_body(
        doc,
        "Đánh giá phân loại hình dáng trên toàn bộ **36 vật thể** có nhãn chuẩn của tập Synthetic Easy "
        "(`outputs/tables/shape_accuracy.csv`) đạt độ chính xác tuyệt đối **100.00% (36/36)**, sai số diện tích trung "
        "bình chỉ **0.1681%** và sai số tọa độ tâm trung bình **0.0063 pixel** (Bảng 5.3 và mẫu 10 vật thể ở Bảng 5.4).",
    )

    sa_groups: dict[str, list[dict[str, str]]] = {}
    total_correct = 0
    all_aerr, all_cerr = [], []
    all_circs, all_exts, all_ars = [], [], []
    for r in shape_rows:
        sa_groups.setdefault(r["true_shape_label"], []).append(r)
        if r["correct"].strip().lower() == "true":
            total_correct += 1
        all_aerr.append(float(r["area_error_pct"]))
        all_cerr.append(float(r["centroid_error_px"]))
        all_circs.append(float(r["circularity"]))
        all_exts.append(float(r["extent"]))
        all_ars.append(float(r["aspect_ratio"]))

    label_vn = {
        "circle": "Hình tròn (circle)",
        "square": "Hình vuông (square)",
        "rectangle": "Hình chữ nhật (rectangle)",
        "triangle": "Hình tam giác (triangle)",
    }
    sa_summary_rows: list[list[str]] = []
    for key in ("circle", "square", "rectangle", "triangle"):
        grp = sa_groups.get(key, [])
        if not grp:
            continue
        n_g = len(grp)
        ok_g = sum(1 for x in grp if x["correct"].strip().lower() == "true")
        aerr = [float(x["area_error_pct"]) for x in grp]
        cerr = [float(x["centroid_error_px"]) for x in grp]
        circs = [float(x["circularity"]) for x in grp]
        exts = [float(x["extent"]) for x in grp]
        ars = [float(x["aspect_ratio"]) for x in grp]
        sa_summary_rows.append(
            [
                label_vn[key],
                f"{ok_g}/{n_g} ({100.0*ok_g/n_g:.0f}%)",
                f"{sum(aerr)/n_g:.4f}%",
                f"{sum(cerr)/n_g:.4f}",
                f"{min(circs):.3f}–{max(circs):.3f}",
                f"{min(exts):.3f}–{max(exts):.3f}",
                f"{min(ars):.2f}–{max(ars):.2f}",
            ]
        )
    if shape_rows:
        n_total = len(shape_rows)
        sa_summary_rows.append(
            [
                f"Tổng hợp ({n_total} vật thể)",
                f"{total_correct}/{n_total} ({100.0*total_correct/n_total:.1f}%)",
                f"{sum(all_aerr)/n_total:.4f}%",
                f"{sum(all_cerr)/n_total:.4f}",
                f"{min(all_circs):.3f}–{max(all_circs):.3f}",
                f"{min(all_exts):.3f}–{max(all_exts):.3f}",
                f"{min(all_ars):.2f}–{max(all_ars):.2f}",
            ]
        )

    add_styled_table(
        doc,
        caption="Bảng 5.3: Tổng hợp độ chính xác phân loại và sai số hình học trên 36 vật thể Synthetic Easy",
        headers=["Lớp hình dáng", "Chính xác", "Lỗi DT TB", "Lỗi tâm (px)", "Circularity", "Extent", "AR"],
        rows=sa_summary_rows,
        col_widths_cm=[3.8, 2.2, 1.9, 1.9, 2.2, 2.2, 1.8],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        body_font_pt=9.6,
        header_font_pt=10.2,
    )

    sample_indices = [0, 1, 2, 3, 6, 7, 16, 24, 26, 27]
    sa_sample_rows = []
    for idx in sample_indices:
        if idx >= len(shape_rows):
            continue
        r = shape_rows[idx]
        sa_sample_rows.append(
            [
                f"{Path(r['filename']).name} (#{r['object_id']})",
                r["true_shape_label"],
                r["pred_shape_label"],
                r["true_area"],
                r["pred_area"],
                f"{float(r['area_error_pct']):.3f}%",
                f"{float(r['centroid_error_px']):.4f}",
                f"{float(r['circularity']):.4f}",
                f"{float(r['extent']):.4f}",
                f"{float(r['aspect_ratio']):.2f}",
            ]
        )
    add_styled_table(
        doc,
        caption="Bảng 5.4: Mẫu chi tiết đặc trưng hình học của 10 vật thể tiêu biểu từ outputs/tables/shape_accuracy.csv",
        headers=["Ảnh (ID)", "Thật", "Dự đoán", "DT thật", "DT đo", "Lỗi DT", "Lỗi tâm", "C", "Extent", "AR"],
        rows=sa_sample_rows,
        col_widths_cm=[3.2, 1.5, 1.5, 1.3, 1.3, 1.4, 1.4, 1.5, 1.5, 1.4],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        body_font_pt=9.0,
        header_font_pt=9.6,
        cell_pad_v=38,
    )

    add_body(
        doc,
        "Một phát hiện hình học thú vị ở Bảng 5.4 là **mọi hình vuông và hình chữ nhật đều giảm đúng 4 pixel diện tích** "
        "(3,025→3,021; 2,210→2,206; 924→920) với **sai số tâm 0.0000 px**, còn **hình tròn có sai số diện tích 0.0000%**. "
        "Nguyên nhân toán học đến từ cấu trúc chữ thập 5 điểm của kernel `ellipse 3×3` trong phép Mở: 4 đỉnh góc vuông "
        "90° bị Erosion xóa và không được Dilation phục hồi, tạo hiệu ứng **bo đúng 4 pixel góc nhọn** đối xứng qua "
        "tâm (nên trọng tâm bất biến hoàn toàn); ngược lại, biên hình tròn không có góc nhọn đơn nên bảo toàn 100% "
        "điểm ảnh. Hình 5.2 xác nhận bốn cụm đặc trưng `(Circularity, Extent)` phân tách hoàn toàn không chồng lấn.",
    )
    add_figure(
        doc,
        "fig5_shape_feature_space.png",
        "Hình 5.2: Không gian đặc trưng hình dáng Circularity theo Extent trên 36 đối tượng của tập Synthetic Easy",
        width_cm=12.4,
    )

    add_body(
        doc,
        "Về hiệu năng thời gian, Bảng 5.5 (trích trực tiếp `outputs/tables/benchmark_summary.csv`) và Hình 5.3 so "
        "sánh thời gian từng giai đoạn giữa Scratch (Two-Pass, BFS) và OpenCV Baseline.",
    )

    bench_table_rows = []
    group_vn = {
        "synthetic": "Synthetic (10 ảnh, 512²)",
        "standard": "Standard coins.png (384×303)",
        "overall": "Tổng hợp (11 ảnh)",
    }
    for r in bench_rows:
        bench_table_rows.append(
            [
                group_vn.get(r["group"], r["group"]),
                f"{float(r['grayscale']):.2f}",
                f"{float(r['threshold']):.2f}",
                f"{float(r['morphology']):.2f}",
                f"{float(r['ccl_two_pass']):.2f}",
                f"{float(r['shape_analysis']):.2f}",
                f"{float(r['total_scratch_ms']):.2f}",
                f"{float(r['total_bfs_ms']):.2f}",
                f"{float(r['total_opencv_ms']):.2f}",
                f"{float(r['speedup_ratio']):.2f}×",
            ]
        )
    add_styled_table(
        doc,
        caption="Bảng 5.5: Hiệu năng thời gian trung bình từng giai đoạn (ms) và tỷ lệ tốc độ (outputs/tables/benchmark_summary.csv)",
        headers=["Nhóm dữ liệu", "Gray", "Otsu", "Morph", "CCL 2P", "Shape", "Tổng 2P", "Tổng BFS", "OpenCV", "2P/CV"],
        rows=bench_table_rows,
        col_widths_cm=[3.6, 1.1, 1.1, 1.25, 1.45, 1.25, 1.5, 1.55, 1.65, 1.55],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        body_font_pt=9.4,
        header_font_pt=9.8,
    )

    add_figure(
        doc,
        "fig6_benchmark_runtime.png",
        "Hình 5.3: Phân rã thời gian thực thi từng giai đoạn của Scratch Two-Pass (trái) và tổng thời gian theo thang logarit giữa Scratch Two-Pass, BFS và OpenCV (phải)",
        width_cm=15.0,
    )

    add_body(
        doc,
        "Phân tích thời gian cho thấy: **Scratch Two-Pass đạt 53.21 ms/ảnh**, nhanh hơn **1.61×** so với **Scratch "
        "BFS (85.50 ms/ảnh)** (và nhanh hơn **2.14×** riêng ở CCL trên `coins.png` có mật độ tiền cảnh dày: 57.61 ms "
        "vs 123.41 ms). Nhờ vector hóa NumPy, ba khâu đầu (`grayscale` 1.82 ms, `threshold` 1.62 ms, `morphology` "
        "1.58 ms) chỉ chiếm tổng cộng **9.4%** thời gian, còn phân tích hình dáng chiếm **9.1%** (4.84 ms). **Nút thắt "
        "cổ chai nằm ở vòng lặp tuần tự CCL Two-Pass chiếm 81.5% tổng thời gian (43.35 / 53.21 ms)** — nguyên nhân "
        "chính tạo ra khoảng cách **49.62×** so với mã C++/SIMD OpenCV (`1.07 ms/ảnh`).",
    )

    # 5.2.3
    add_h3(doc, "5.2.3. Ví dụ trực quan kết quả và Phân tích ca lỗi")
    add_body(
        doc,
        "Hình 5.4 và Hình 5.5 minh họa tiến trình 6 bước từ ảnh gốc đến ảnh gán nhãn chú thích trên `synth_easy_02.png` "
        "(đếm và phân loại chính xác 8/8 vật thể) và `coins.png` (đếm chính xác 24/24 đồng xu, ngưỡng Otsu `T = 107`).",
    )
    add_figure(
        doc,
        "fig1_pipeline_synthetic.png",
        "Hình 5.4: Minh họa trực quan 6 giai đoạn xử lý của hệ thống trên ảnh tổng hợp synth_easy_02.png (8/8 vật thể chính xác)",
        width_cm=14.6,
    )
    add_figure(
        doc,
        "fig2_pipeline_coins.png",
        "Hình 5.5: Minh họa trực quan 6 giai đoạn xử lý của hệ thống trên ảnh chuẩn thực tế coins.png (N = 24, Otsu T = 107)",
        width_cm=14.6,
    )

    add_body(
        doc,
        "**Ca lỗi 1 — 6/24 đối tượng nhãn `other` trên `coins.png` (18 `circle`, 6 `other`):** Dù số đếm đạt 24/24, "
        "do ánh sáng nền giảm dần từ góc trên-trái xuống dưới-phải, một ngưỡng toàn cục duy nhất `T = 107` vừa khiến "
        "mảng nền sáng biên trên-trái (`#1`, 8,285 px) vượt ngưỡng dính mép trên, vừa làm bóng đổ và họa tiết tối trên "
        "5 đồng xu (`#13`, `#16`, `#18`, `#22`, `#23`) bị khuyết biên hoặc đục lỗ sâu vượt kích thước lấp của Closing "
        "3×3, kéo `Circularity < 0.78` hoặc `Extent < 0.70` (Bảng 5.6).",
    )

    coins_other_rows = [
        ["#1 (Biên trên-trái)", "8,285", "857.7", "0.142", "0.382", "3.96", "Nền trên-trái sáng vượt T=107, dính biên trên & xu góc"],
        ["#13 (Cột phải, H2)", "1,142", "146.3", "0.671", "0.732", "1.03", "Bóng đổ khoét sâu mép xu làm tăng chu vi, C < 0.78"],
        ["#16 (Cột phải, H3)", "3,055", "222.5", "0.776", "0.758", "1.05", "Khuyết biên nhẹ sát ngưỡng (C = 0.776 < 0.780)"],
        ["#18 (H3, cột 5)", "1,368", "188.8", "0.482", "0.691", "1.02", "Bóng tối cắt lõm biên và tạo lỗ làm giảm cả C & Extent"],
        ["#22 (H4, cột 1)", "2,176", "187.2", "0.780", "0.694", "1.04", "Lỗ rỗng giữa xu lớn hơn kernel 3×3 làm Extent = 0.694"],
        ["#23 (H4, cột 3)", "1,973", "206.0", "0.584", "0.666", "1.10", "Bóng đổ mép dưới gây răng cưa mạnh, giảm C & Extent"],
    ]
    add_styled_table(
        doc,
        caption="Bảng 5.6: Chi tiết 6 đối tượng mang nhãn other trên ảnh coins.png và nguyên nhân sai lệch hình học",
        headers=["ID đối tượng", "DT", "Chu vi", "C", "Extent", "AR", "Nguyên nhân vật lý & hình học"],
        rows=coins_other_rows,
        col_widths_cm=[2.8, 1.3, 1.4, 1.2, 1.3, 1.1, 6.9],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
        body_font_pt=9.4,
        header_font_pt=10.0,
        cell_pad_v=38,
    )

    add_body(
        doc,
        "**Ca lỗi 2 — Đếm thiếu 8/10 trên `synth_hard_02.png` (Hình 5.6):** Trên ảnh gốc có 10 vật thể gồm 6 hình rời "
        "và 2 cặp hình tròn tiếp xúc dính nhau. Do vùng tiếp xúc rộng hơn kernel `ellipse 3×3`, CCL (ở cả Scratch lẫn "
        "OpenCV) hợp nhất mỗi cặp thành một thành phần hình số 8 duy nhất (`#3`: diện tích 6,609 px, `C = 0.555`, "
        "`Extent = 0.542`; `#7`: diện tích 6,193 px, `C = 0.563`, `Extent = 0.646`), gây đếm thiếu 8/10 (sai số −2) "
        "đồng thời đẩy cả hai cụm dính vào miền quyết định của `triangle`. Đây là giới hạn bản chất của CCL thuần túy.",
    )
    add_figure(
        doc,
        "fig7_failure_cases.png",
        "Hình 5.6: Phân tích ca lỗi vật thể dính nhau gây đếm thiếu (8 so với 10, sai số −2) và lệch nhãn phân loại trên synth_hard_02.png",
        width_cm=15.0,
    )


# ---------------------------------------------------------------------------
# Chapter 6: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
# ---------------------------------------------------------------------------


def build_chapter_6(doc: Document) -> None:
    add_chapter_heading(doc, "CHƯƠNG 6: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", page_break=True)

    add_h2(doc, "6.1. Kết luận rút ra")
    add_body(
        doc,
        "Đồ án đã thiết kế, hiện thực hóa và kiểm chứng thành công hệ thống đếm và phân tích hình dáng vật thể **từ "
        "con số không** bằng Python thuần và NumPy tuân thủ tuyệt đối `RULES.md`. Bốn kết quả nổi bật đạt được gồm:",
    )
    add_bullet(
        doc,
        "Hoàn thiện lõi thuật toán minh bạch: ",
        "Toàn bộ 6 module cốt lõi (chuyển xám BT.601, Otsu vector hóa, 5 phép hình thái học bằng shifted slices, "
        "Union-Find Two-Pass & BFS, dò biên Moore-Neighbor và luật phân loại) được viết tường minh, bảo vệ bởi AST "
        "import guard và đạt **70/70 unit tests PASS**.",
    )
    add_bullet(
        doc,
        "Độ chính xác tương đương tuyệt đối OpenCV: ",
        "Đạt **MAE = 0.1818**, **Exact Match Rate = 90.91%** (10/11 ảnh đúng tuyệt đối, gồm 24/24 đồng xu trên "
        "`coins.png`), trùng khớp 100% số đếm với OpenCV (`area_mae = 0.0`, `centroid_mae < 10⁻⁶ px`).",
    )
    add_bullet(
        doc,
        "Phân loại hình dáng chính xác 100% (36/36): ",
        "Đạt sai số diện tích trung bình 0.1681%, sai số tâm 0.0063 px trên Synthetic Easy, đồng thời giải thích chính "
        "xác hiện tượng bo 4 pixel góc nhọn do phần tử cấu trúc `ellipse 3×3`.",
    )
    add_bullet(
        doc,
        "Định lượng rõ hiệu năng và nút thắt: ",
        "Scratch Two-Pass đạt **53.21 ms/ảnh** (nhanh hơn BFS `85.50 ms` gấp 1.61×), trong đó các bước NumPy chỉ tốn "
        "9.4% còn vòng lặp CCL trong CPython chiếm **81.5%** — giải thích chính xác tỷ lệ 49.62× so với OpenCV (`1.07 ms`).",
    )

    add_h2(doc, "6.2. Hạn chế của hệ thống")
    add_bullet(
        doc,
        "Chưa tách được vật thể dính nhau hoặc chồng lấp: ",
        "CCL thuần túy gộp các đối tượng tiếp xúc thành một vùng duy nhất (như 2 cặp hình tròn trên `synth_hard_02.png`).",
    )
    add_bullet(
        doc,
        "Nhạy cảm với chiếu sáng không đều và bóng đổ: ",
        "Phân ngưỡng toàn cục Otsu tạo vùng nền sáng giả và lỗ rỗng sâu trên ảnh thực có gradient sáng mạnh (`coins.png`).",
    )
    add_bullet(
        doc,
        "Phụ thuộc hướng xoay trục của Extent: ",
        "Khung bao song song trục khiến `Extent` của hình vuông/chữ nhật xoay nghiêng 45° giảm mạnh, dễ gây nhầm lớp.",
    )
    add_bullet(
        doc,
        "Tốc độ CCL chưa đạt thời gian thực ở độ phân giải cao: ",
        "Vòng lặp từng điểm ảnh trên CPython chưa đủ nhanh cho luồng video Full HD 30–60 FPS.",
    )

    add_h2(doc, "6.3. Hướng nghiên cứu và phát triển")
    add_bullet(
        doc,
        "Phân ngưỡng thích nghi cục bộ (Adaptive / Sauvola): ",
        "Cài đặt ngưỡng cục bộ dùng ảnh tích phân (Integral Image) thuần NumPy O(H·W) để khắc phục ánh sáng không đều.",
    )
    add_bullet(
        doc,
        "Distance Transform kết hợp Marker-Controlled Watershed: ",
        "Tìm cực đại khoảng cách Euclid làm hạt giống và phân đoạn lưu vực để tách chính xác các vật thể chạm nhau.",
    )
    add_bullet(
        doc,
        "Đặc trưng bất biến phép quay: ",
        "Bổ sung Convex Hull, xấp xỉ đa giác Ramer–Douglas–Peucker đếm đỉnh, khung bao xoay tối thiểu và 7 mô-men Hu.",
    )
    add_bullet(
        doc,
        "Tăng tốc nút thắt CCL: ",
        "Chuyển sang Run-Length CCL trong Python hoặc biên dịch JIT `Numba`/`Cython` cho riêng `ccl_two_pass` để tiệm cận tốc độ OpenCV (~2–3 ms/ảnh).",
    )
    add_bullet(
        doc,
        "Giao diện web demo tương tác: ",
        "Xây dựng ứng dụng Streamlit/Gradio cho phép tải ảnh, tùy chỉnh ngưỡng/kernel trực tiếp và xuất bảng thống kê.",
    )


# ---------------------------------------------------------------------------
# TÀI LIỆU THAM KHẢO
# ---------------------------------------------------------------------------


def build_references(doc: Document) -> None:
    add_chapter_heading(doc, "TÀI LIỆU THAM KHẢO", page_break=True)

    refs = [
        "[1] R. C. Gonzalez and R. E. Woods, Digital Image Processing, 4th ed. New York, NY, USA: Pearson, 2018.",
        "[2] N. Otsu, \"A threshold selection method from gray-level histograms,\" IEEE Trans. Syst., Man, Cybern., vol. 9, no. 1, pp. 62–66, Jan. 1979.",
        "[3] K. Wu, E. Otoo, and K. Suzuki, \"Optimizing two-pass connected-component labeling algorithms,\" Pattern Analysis and Applications, vol. 12, no. 2, pp. 117–135, Jun. 2009.",
        "[4] A. Rosenfeld and J. L. Pfaltz, \"Sequential operations in digital picture processing,\" J. ACM, vol. 13, no. 4, pp. 471–494, Oct. 1966.",
        "[5] R. M. Haralick and L. G. Shapiro, Computer and Robot Vision, vol. 1. Reading, MA, USA: Addison-Wesley, 1992.",
        "[6] R. E. Tarjan, \"Efficiency of a good but not linear set union algorithm,\" J. ACM, vol. 22, no. 2, pp. 215–225, Apr. 1975.",
        "[7] OpenCV Development Team, \"OpenCV Documentation: Thresholding, Morphology & Connected Components,\" 2025. https://docs.opencv.org/",
        "[8] C. R. Harris et al., \"Array programming with NumPy,\" Nature, vol. 585, pp. 357–362, Sep. 2020.",
        "[9] S. van der Walt et al., \"scikit-image: image processing in Python,\" PeerJ, vol. 2, e453, Jun. 2014.",
        "[10] Huỳnh Văn Sơn, Bài giảng học phần Phân tích Xử lý Ảnh (MTH10317), Khoa Toán – Tin học, Trường ĐH Khoa học Tự nhiên – ĐHQG TP.HCM, 2026.",
    ]

    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        r = p.add_run(ref)
        set_run_font(r, FONT_BODY, 12.5, color=TEXT_RGB)


# ---------------------------------------------------------------------------
# Main Builder & Verification Summary
# ---------------------------------------------------------------------------


def build_report(logos: list[tuple[str, bytes]] | None = None) -> Path:
    """Assemble the complete academic Word report and write it to OUTPUT_DOCX."""
    dataset_rows = load_csv_rows(TABLES_DIR / "dataset_results.csv")
    bench_rows = load_csv_rows(TABLES_DIR / "benchmark_summary.csv")
    shape_rows = load_csv_rows(TABLES_DIR / "shape_accuracy.csv")
    meta_rows = load_csv_rows(DATA_DIR / "synthetic_metadata.csv")
    if logos is None:
        logos = extract_template_logos()

    doc = Document()
    configure_styles(doc)
    enable_update_fields_on_open(doc)

    build_cover_page(doc, logos)
    setup_body_section(doc)
    build_front_matter(doc)
    build_chapter_1(doc)
    build_chapter_2(doc)
    build_chapter_3(doc, meta_rows)
    build_chapter_4(doc)
    build_chapter_5(doc, dataset_rows, bench_rows, shape_rows)
    build_chapter_6(doc)
    build_references(doc)

    OUTPUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT_DOCX))
    return OUTPUT_DOCX


def inspect_report(docx_path: Path) -> dict[str, int]:
    """Compute structural statistics for the generated Word document."""
    doc = Document(str(docx_path))
    body_words = sum(len(p.text.split()) for p in doc.paragraphs)
    table_words = 0
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                table_words += sum(len(p.text.split()) for p in cell.paragraphs)

    with zipfile.ZipFile(docx_path, "r") as zf:
        media = [n for n in zf.namelist() if n.startswith("word/media/")]

    return {
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "embedded_images": len(media),
        "body_words": body_words,
        "table_words": table_words,
        "total_words": body_words + table_words,
    }


def main() -> None:
    logos = extract_template_logos()
    if logos:
        print(f"Extracted {len(logos)} logo(s) from {TEMPLATE_SAMPLE.name}: {[n for n, _ in logos]}")
    else:
        print(f"Note: {TEMPLATE_SAMPLE.name} not found in workspace root; cover page generated without template logos.")

    out_path = build_report(logos=logos)
    stats = inspect_report(out_path)
    print(f"Successfully generated: {out_path}")
    print(f"  File size       : {out_path.stat().st_size / 1024:.1f} KB")
    print(f"  Paragraphs      : {stats['paragraphs']}")
    print(f"  Tables          : {stats['tables']}")
    print(f"  Embedded images : {stats['embedded_images']}")
    print(f"  Body words      : {stats['body_words']:,}")
    print(f"  Table words     : {stats['table_words']:,}")
    print(f"  Total words     : {stats['total_words']:,}")


if __name__ == "__main__":
    main()
