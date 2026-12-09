#!/usr/bin/env python3
"""Sinh khóa luận Word từ src/*.md.

    python build_docx.py            -> build/KhoaLuan_ITMN.docx

Cú pháp nguồn (src/*.md, UTF-8):
  # Tiêu đề            chương (tự đánh "Chương N."), sang trang mới
  ## / ###             mục cấp 2 / 3 (tự đánh N.M. / N.M.K.)
  #### Tiêu đề         đề mục không đánh số (đậm)
  #! Tiêu đề           tiêu đề không đánh số cấp 1 (TLTK, Phụ lục...), sang trang mới
  ![fig:id](path) Chú thích     hình; path rỗng hoặc không tồn tại -> khung giữ chỗ
  Table: tab:id Chú thích        dòng ngay trước một bảng markdown
  $$ biểu thức $$ {#eq:id}       công thức đánh số (N.k)
  @fig:id @tab:id @eq:id         tham chiếu chéo -> Hình N.k / Bảng N.k / (N.k)
  [@key] [@a; @b]                trích dẫn IEEE, đánh số theo thứ tự xuất hiện (src/refs.md: "key: nội dung")
  **đậm** *nghiêng* `mã` x_{sub} x^{sup}
  - gạch đầu dòng, 1. đánh số
  Đoạn có [CẦN BỔ SUNG...] được tô vàng.
Các chương nằm trong ch*.md và appendix.md; front.md chứa lời cảm ơn, tóm tắt, abstract, bảng viết tắt (các khối
bắt đầu bằng "#! ").
"""
import os
import re
import sys
sys.stdout.reconfigure(encoding="utf-8")

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX, WD_TAB_ALIGNMENT, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
OUT = os.path.join(ROOT, "build", "KhoaLuan_ITMN.docx")
FONT = "Times New Roman"
BODY_PT = 13
CAP_FIG = "Chu thich hinh"
CAP_TAB = "Chu thich bang"

META = dict(
    title_vi="HIỆN THỰC HỆ THỐNG SOC CHO MẠNG ITMN (INCEPTION-TIME MAMBA NETWORK) ĐỂ PHÂN LOẠI TÍN HIỆU ECG 12 ĐẠO TRÌNH",
    title_en="SOC IMPLEMENTATION OF THE ITMN (INCEPTION-TIME MAMBA NETWORK) FOR 12-LEAD ECG SIGNAL CLASSIFICATION",
    students=[("LÊ ANH TUẤN", "23521712"), ("NGUYỄN HOÀNG HẢI VĂN", "23521771")],
    advisor="TS. TRẦN THỊ ĐIỂM",
    year="2027",
)


# ---------------------------------------------------------------------------------------------------------------- parse
def read(name):
    p = os.path.join(SRC, name)
    return open(p, encoding="utf-8").read() if os.path.exists(p) else ""


def chapter_files():
    fs = sorted(f for f in os.listdir(SRC) if re.fullmatch(r"ch\d+\.md", f))
    return [f for f in fs] + (["appendix.md"] if os.path.exists(os.path.join(SRC, "appendix.md")) else [])


def load_refs():
    refs = {}
    for line in read("refs.md").splitlines():
        m = re.match(r"^([\w\-]+):\s*(.+)$", line.strip())
        if m:
            refs[m.group(1)] = m.group(2)
    return refs


class Labels:
    """Pass 1: number chapters, figures, tables, equations and citations."""

    def __init__(self):
        self.map = {}
        self.cite_order = []

    def scan(self, files):
        n = 0
        appendix = False
        ch = "0"
        for f in files:
            k = {"fig": 0, "tab": 0, "eq": 0}
            for line in read(f).splitlines():
                if line.startswith("#! "):
                    if "PHỤ LỤC" in line.upper():
                        appendix, n = True, 0
                    continue
                if re.match(r"^# [^#!]", line):
                    n += 1
                    ch = chr(64 + n) if appendix else str(n)
                    k = {"fig": 0, "tab": 0, "eq": 0}
                    continue
                for kind, rx in (("fig", r"^!\[fig:([\w\-]+)\]"), ("tab", r"^Table:\s*tab:([\w\-]+)"),
                                 ("eq", r"\{#eq:([\w\-]+)\}")):
                    m = re.search(rx, line)
                    if m:
                        k[kind] += 1
                        self.map[f"{kind}:{m.group(1)}"] = f"{ch}.{k[kind]}"
                for m in re.finditer(r"\[@([^\]]+)\]", line):
                    for key in re.split(r";\s*", m.group(1)):
                        key = key.lstrip("@").strip()
                        if key not in self.cite_order:
                            self.cite_order.append(key)

    def ref(self, kind, key):
        n = self.map.get(f"{kind}:{key}")
        if n is None:
            print(f"  ! tham chiếu chưa định nghĩa: {kind}:{key}")
            n = "??"
        return {"fig": f"Hình {n}", "tab": f"Bảng {n}", "eq": f"({n})"}[kind]

    def cite(self, keys):
        nums = []
        for key in re.split(r";\s*", keys):
            key = key.lstrip("@").strip()
            nums.append(self.cite_order.index(key) + 1)
        nums.sort()
        # gom dải liên tiếp: [2]–[4]
        out, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            out.append(f"[{nums[i]}]–[{nums[j]}]" if j - i >= 2 else ", ".join(f"[{n}]" for n in nums[i:j + 1]))
            i = j + 1
        return ", ".join(out)


# ------------------------------------------------------------------------------------------------------------- styling
def set_run_font(run, size=None, bold=None, italic=None, name=FONT):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), name)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def style_font(st, size, bold=False, italic=False, color=True):
    st.font.name = FONT
    st.font.size = Pt(size)
    st.font.bold = bold
    st.font.italic = italic
    if color:
        st.font.color.rgb = RGBColor(0, 0, 0)
    rpr = st.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), FONT)
    for t in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(t)) is not None:
            del rfonts.attrib[qn(t)]


def setup_styles(doc):
    st = doc.styles
    n = st["Normal"]
    style_font(n, BODY_PT)
    pf = n.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size, bold, italic, before, after in (("Heading 1", 16, True, False, 0, 18),
                                                     ("Heading 2", 14, True, False, 12, 6),
                                                     ("Heading 3", 13, True, True, 10, 6),
                                                     ("Heading 4", 13, True, False, 6, 3)):
        h = st[name]
        style_font(h, size, bold, italic)
        h.paragraph_format.space_before = Pt(before)
        h.paragraph_format.space_after = Pt(after)
        h.paragraph_format.line_spacing = 1.5
        h.paragraph_format.keep_with_next = True
        h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        h.paragraph_format.first_line_indent = Cm(0)
    st["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for name in (CAP_FIG, CAP_TAB):
        c = st.add_style(name, 1)
        c.base_style = n
        style_font(c, 12, False, True)
        c.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.first_line_indent = Cm(0)
        c.paragraph_format.space_before = Pt(3)
        c.paragraph_format.space_after = Pt(9)
        c.paragraph_format.line_spacing = 1.15
    st[CAP_TAB].paragraph_format.keep_with_next = True
    for nm in ("List Bullet", "List Number"):
        style_font(st[nm], BODY_PT)
    tb = st.add_style("Bang noi dung", 1)
    tb.base_style = n
    style_font(tb, 11)
    tb.paragraph_format.line_spacing = 1.1
    tb.paragraph_format.space_after = Pt(0)
    tb.paragraph_format.first_line_indent = Cm(0)
    tb.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for i in (1, 2, 3):
        try:
            t = st[f"TOC {i}"]
        except KeyError:
            t = st.add_style(f"TOC {i}", 1)
        style_font(t, 13, bold=(i == 1))
        t.paragraph_format.left_indent = Cm(0.6 * (i - 1))
        t.paragraph_format.space_after = Pt(0)
        t.paragraph_format.line_spacing = 1.3


def setup_page(section):
    section.page_height, section.page_width = Cm(29.7), Cm(21.0)
    section.left_margin, section.right_margin = Cm(3.0), Cm(2.0)
    section.top_margin, section.bottom_margin = Cm(2.0), Cm(2.0)
    section.header_distance = section.footer_distance = Cm(1.0)


def page_number_format(section, fmt, start=1):
    sp = section._sectPr
    pg = sp.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sp.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))


def footer_page_field(section):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    add_field(p, "PAGE")


def add_field(par, instr, placeholder=""):
    r = par.add_run()
    b = OxmlElement("w:fldChar")
    b.set(qn("w:fldCharType"), "begin")
    b.set(qn("w:dirty"), "true")
    r._element.append(b)
    r2 = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r2._element.append(it)
    r3 = par.add_run()
    s = OxmlElement("w:fldChar")
    s.set(qn("w:fldCharType"), "separate")
    r3._element.append(s)
    r4 = par.add_run(placeholder)
    set_run_font(r4, BODY_PT)
    r5 = par.add_run()
    e = OxmlElement("w:fldChar")
    e.set(qn("w:fldCharType"), "end")
    r5._element.append(e)


def update_fields_on_open(doc):
    s = doc.settings.element
    u = OxmlElement("w:updateFields")
    u.set(qn("w:val"), "true")
    s.append(u)


def shade(cell, hex_fill):
    tcpr = cell._element.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_fill)
    tcpr.append(sh)


# -------------------------------------------------------------------------------------------------------- inline text
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|_\{[^}]+\}|\^\{[^}]+\})")


class Writer:
    def __init__(self, doc, labels, refs):
        self.doc, self.L, self.refs = doc, labels, refs
        self.ch = 0
        self.sec = [0, 0]
        self.appendix = False

    # inline
    def resolve(self, text):
        text = re.sub(r"\[@([^\]]+)\]", lambda m: self.L.cite(m.group(1)), text)
        text = re.sub(r"@(fig|tab|eq):([\w\-]+)", lambda m: self.L.ref(m.group(1), m.group(2)), text)
        return text

    def runs(self, par, text, size=None, bold=None, italic=None):
        text = self.resolve(text)
        hl = "CẦN BỔ SUNG" in text or "HÌNH CHƯA VẼ" in text
        for tok in INLINE.split(text):
            if not tok:
                continue
            b, i, sub, sup, mono = bold, italic, False, False, False
            if tok.startswith("**"):
                tok, b = tok[2:-2], True
            elif tok.startswith("`"):
                tok, mono = tok[1:-1], True
            elif tok.startswith("_{"):
                tok, sub = tok[2:-1], True
            elif tok.startswith("^{"):
                tok, sup = tok[2:-1], True
            elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
                tok, i = tok[1:-1], True
            r = par.add_run(tok)
            if mono:
                set_run_font(r, (size or BODY_PT) - 2, b, i, name="Consolas")
            else:
                set_run_font(r, size, b, i)
            r.font.subscript = sub or None
            r.font.superscript = sup or None
            if hl and "CẦN BỔ SUNG" in tok or "HÌNH CHƯA VẼ" in tok:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        return par

    # blocks
    def para(self, text, indent=True):
        p = self.doc.add_paragraph()
        if indent:
            p.paragraph_format.first_line_indent = Cm(1.0)
        self.runs(p, text)
        if "[CẦN BỔ SUNG" in text:
            for r in p.runs:
                if "CẦN BỔ SUNG" in r.text:
                    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        return p

    def heading(self, level, text, numbered=True, new_page=False):
        if level == 1:
            if numbered:
                self.ch += 1
                self.sec = [0, 0]
                label = (f"PHỤ LỤC {chr(64 + self.ch)}. " if self.appendix else f"Chương {self.ch}. ")
                text = label + text.upper()
            else:
                text = text.upper()
        elif level == 2 and numbered:
            self.sec = [self.sec[0] + 1, 0]
            text = f"{self._chnum()}.{self.sec[0]}. {text}"
        elif level == 3 and numbered:
            self.sec[1] += 1
            text = f"{self._chnum()}.{self.sec[0]}.{self.sec[1]}. {text}"
        h = self.doc.add_heading(level=level)
        if new_page:
            h.paragraph_format.page_break_before = True
        self.runs(h, text)
        return h

    def _chnum(self):
        return chr(64 + self.ch) if self.appendix else str(self.ch)

    def figure(self, key, path, caption):
        num = self.L.map.get(f"fig:{key}", "??")
        full = os.path.join(ROOT, path) if path else ""
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.keep_with_next = True
        if full and os.path.isfile(full):
            p.add_run().add_picture(full, width=Cm(15.5))
        else:
            t = self.doc.add_table(rows=1, cols=1)
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            c = t.rows[0].cells[0]
            c.width = Cm(15)
            cp = c.paragraphs[0]
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = cp.add_run(f"[HÌNH CHƯA VẼ – Hình {num}]\n{path or 'xem 02_DANH_SACH_HINH.md'}")
            set_run_font(r, 12, True)
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            for _ in range(3):
                c.add_paragraph()
        cap = self.doc.add_paragraph(style=CAP_FIG)
        self.runs(cap, f"Hình {num}. ", bold=True, italic=False)
        self.runs(cap, caption)

    def table(self, key, caption, rows):
        num = self.L.map.get(f"tab:{key}", "??")
        cap = self.doc.add_paragraph(style=CAP_TAB)
        self.runs(cap, f"Bảng {num}. ", bold=True, italic=False)
        self.runs(cap, caption)
        self.md_table(rows)

    def md_table(self, rows):
        cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
        cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
        ncol = max(len(r) for r in cells)
        t = self.doc.add_table(rows=len(cells), cols=ncol)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, r in enumerate(cells):
            for j in range(ncol):
                c = t.cell(i, j)
                c.paragraphs[0].style = self.doc.styles["Bang noi dung"]
                txt = r[j] if j < len(r) else ""
                self.runs(c.paragraphs[0], txt, size=11, bold=(True if i == 0 else None))
                if i == 0:
                    shade(c, "D9E2F3")
                    c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        # khoảng trống sau bảng
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(3)

    def equation(self, expr, key):
        num = self.L.map.get(f"eq:{key}", "??") if key else None
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run("\t")
        self.runs(p, expr, italic=None)
        for r in p.runs[1:]:
            if r.font.name != "Consolas":
                set_run_font(r, BODY_PT, name="Cambria Math")
        if num:
            r = p.add_run(f"\t({num})")
            set_run_font(r, BODY_PT)

    def code_block(self, code):
        """Khung thuật toán: bảng 1 ô, chữ Consolas, giữ nguyên khoảng trắng."""
        t = self.doc.add_table(rows=1, cols=1)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        c = t.rows[0].cells[0]
        c.width = Cm(16)
        for n, ln in enumerate(code):
            p = c.paragraphs[0] if n == 0 else c.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf = p.paragraph_format
            pf.first_line_indent = Cm(0)
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            pf.line_spacing = 1.0
            pf.keep_with_next = n < len(code) - 1
            r = p.add_run(ln if ln.strip() else " ")
            set_run_font(r, 10, name="Consolas")

    def restart_numbering(self):
        """Mỗi danh sách đánh số bắt đầu từ 1: tạo w:num mới cùng abstractNum với style List Number."""
        numbering = self.doc.part.numbering_part.element
        base = self.doc.styles["List Number"].element.pPr.numPr.numId.val
        num = numbering.add_num(numbering.num_having_numId(base).abstractNumId.val)
        num.add_lvlOverride(ilvl=0).add_startOverride(1)
        self.num_id = num.numId

    def bullet(self, text, numbered=False):
        p = self.doc.add_paragraph(style="List Number" if numbered else "List Bullet")
        if numbered:
            numpr = p._p.get_or_add_pPr().get_or_add_numPr()
            numpr.get_or_add_ilvl().val = 0
            numpr.get_or_add_numId().val = self.num_id
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(3)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        self.runs(p, text)

    # file
    def body(self, text):
        lines = text.splitlines()
        i, buf = 0, []

        def flush():
            if buf:
                self.para(" ".join(s.strip() for s in buf))
                buf.clear()

        while i < len(lines):
            ln = lines[i]
            s = ln.strip()
            if not s or s.startswith("<!--"):
                flush()
                if s.startswith("<!--"):
                    while "-->" not in lines[i]:
                        i += 1
                i += 1
                continue
            if s.startswith("```"):
                flush()
                code = []
                i += 1
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    code.append(lines[i].rstrip("\r"))
                    i += 1
                self.code_block(code)
                i += 1
                continue
            if s.startswith("#! "):
                flush()
                if "PHỤ LỤC" in s.upper() and not self.appendix:
                    self.appendix = True
                    self.ch = 0
                self.heading(1, s[3:], numbered=False, new_page=True)
            elif s.startswith("#### "):
                flush()
                self.heading(4, s[5:], numbered=False)
            elif s.startswith("### "):
                flush()
                self.heading(3, s[4:])
            elif s.startswith("## "):
                flush()
                self.heading(2, s[3:])
            elif s.startswith("# "):
                flush()
                self.heading(1, s[2:], new_page=True)
            elif s.startswith("![fig:"):
                flush()
                m = re.match(r"!\[fig:([\w\-]+)\]\(([^)]*)\)\s*(.*)", s)
                self.figure(m.group(1), m.group(2), m.group(3))
            elif s.startswith("Table:"):
                flush()
                m = re.match(r"Table:\s*tab:([\w\-]+)\s*(.*)", s)
                rows = []
                i += 1
                while i < len(lines) and lines[i].strip().startswith("|"):
                    rows.append(lines[i])
                    i += 1
                self.table(m.group(1), m.group(2), rows)
                continue
            elif s.startswith("|"):
                flush()
                rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    rows.append(lines[i])
                    i += 1
                self.md_table(rows)
                continue
            elif s.startswith("$$"):
                flush()
                m = re.match(r"\$\$(.+?)\$\$\s*(\{#eq:([\w\-]+)\})?", s)
                self.equation(m.group(1).strip(), m.group(3))
            elif re.match(r"^- ", s):
                flush()
                self.bullet(s[2:])
            elif re.match(r"^\d+\. ", s):
                flush()
                if s.startswith("1. ") or not hasattr(self, "num_id"):
                    self.restart_numbering()
                self.bullet(re.sub(r"^\d+\. ", "", s), numbered=True)
            else:
                buf.append(s)
            i += 1
        flush()


# ---------------------------------------------------------------------------------------------------------- sections
def centered(doc, text, size=13, bold=False, italic=False, before=0, after=0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.2
    r = p.add_run(text)
    set_run_font(r, size, bold, italic)
    return p


def cover(doc, inner):
    centered(doc, "ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH", 14, True)
    centered(doc, "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN", 14, True)
    centered(doc, "KHOA KỸ THUẬT MÁY TÍNH", 14, True, after=60)
    for name, mssv in META["students"]:
        centered(doc, f"{name} – {mssv}" if inner else name, 14, True)
    centered(doc, "", after=40)
    centered(doc, "KHÓA LUẬN TỐT NGHIỆP", 16, True, after=24)
    centered(doc, META["title_vi"], 18, True, after=12)
    centered(doc, META["title_en"], 14, True, after=60)
    centered(doc, "CỬ NHÂN NGÀNH KỸ THUẬT MÁY TÍNH", 14, True, after=40 if inner else 120)
    if inner:
        centered(doc, "GIẢNG VIÊN HƯỚNG DẪN", 14, True)
        centered(doc, META["advisor"], 14, True, after=60)
    centered(doc, f"TP. HỒ CHÍ MINH, {META['year']}", 14, True)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def council_page(doc):
    centered(doc, "THÔNG TIN HỘI ĐỒNG CHẤM KHÓA LUẬN TỐT NGHIỆP", 14, True, after=12)
    p = doc.add_paragraph("Hội đồng chấm khóa luận tốt nghiệp, thành lập theo Quyết định số ……………………… ngày "
                          "……………………… của Hiệu trưởng Trường Đại học Công nghệ Thông tin.")
    for line in ("1. ……………………………………… – Chủ tịch.", "2. ……………………………………… – Thư ký.",
                 "3. ……………………………………… – Ủy viên.", "4. ……………………………………… – Ủy viên."):
        doc.add_paragraph(line)


def list_page(doc, title, instr, placeholder):
    h = doc.add_paragraph()
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h.paragraph_format.page_break_before = True
    r = h.add_run(title)
    set_run_font(r, 16, True)
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    add_field(p, instr, placeholder)


def main():
    files = chapter_files()
    labels = Labels()
    labels.scan(files)
    refs = load_refs()
    missing = [k for k in labels.cite_order if k not in refs]
    if missing:
        print("  ! khóa trích dẫn chưa có trong refs.md:", ", ".join(missing))

    doc = Document()
    setup_styles(doc)
    sec = doc.sections[0]
    setup_page(sec)

    cover(doc, inner=False)
    cover(doc, inner=True)
    council_page(doc)

    # front matter, đánh số La Mã
    s2 = doc.add_section(WD_SECTION.NEW_PAGE)
    setup_page(s2)
    page_number_format(s2, "lowerRoman", 1)
    footer_page_field(s2)
    w = Writer(doc, labels, refs)
    front = read("front.md")
    blocks = re.split(r"(?m)^(?=#! )", front)
    ack = [b for b in blocks if b.startswith("#! LỜI CẢM ƠN")]
    rest = [b for b in blocks if b.startswith("#! ") and not b.startswith("#! LỜI CẢM ƠN")]
    first = True
    for b in ack:
        title, body = b.split("\n", 1)
        h = centered(doc, title[3:].strip().upper(), 16, True, after=12)
        w.body(body)
        first = False
    list_page(doc, "MỤC LỤC", 'TOC \\o "1-3" \\h \\z \\u', "[Nhấn F9 / chọn Update Field để cập nhật mục lục]")
    list_page(doc, "DANH MỤC HÌNH", f'TOC \\h \\z \\t "{CAP_FIG},1"', "[Nhấn F9 để cập nhật danh mục hình]")
    list_page(doc, "DANH MỤC BẢNG", f'TOC \\h \\z \\t "{CAP_TAB},1"', "[Nhấn F9 để cập nhật danh mục bảng]")
    for b in rest:
        title, body = b.split("\n", 1)
        h = centered(doc, title[3:].strip().upper(), 16, True, after=12)
        h.paragraph_format.page_break_before = True
        w.body(body)

    # thân bài, đánh số Ả Rập
    s3 = doc.add_section(WD_SECTION.NEW_PAGE)
    setup_page(s3)
    page_number_format(s3, "decimal", 1)
    footer_page_field(s3)
    firstch = True
    for f in files:
        txt = read(f)
        if firstch:  # chương đầu không cần ngắt trang vì đã sang section mới
            txt = txt.replace("# ", "# ", 1)
        w.body(txt)
        if f.startswith("ch") and f == [x for x in files if x.startswith("ch")][-1]:
            # TLTK sau chương cuối
            h = doc.add_heading(level=1)
            h.paragraph_format.page_break_before = True
            w.runs(h, "TÀI LIỆU THAM KHẢO")
            for n, key in enumerate(labels.cite_order, 1):
                p = doc.add_paragraph()
                p.paragraph_format.first_line_indent = Cm(-1.0)
                p.paragraph_format.left_indent = Cm(1.0)
                p.paragraph_format.line_spacing = 1.2
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.add_run().text = ""
                w.runs(p, f"[{n}]  " + refs.get(key, f"[CẦN BỔ SUNG: tài liệu '{key}']"))
        firstch = False

    update_fields_on_open(doc)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    try:
        doc.save(OUT)
    except PermissionError:
        alt = OUT.replace(".docx", "_moi.docx")
        doc.save(alt)
        print("  ! file đang mở trong Word, đã lưu sang", alt)
        return
    print("OK ->", OUT, "| hình:", sum(1 for k in labels.map if k.startswith("fig")),
          "bảng:", sum(1 for k in labels.map if k.startswith("tab")), "TLTK:", len(labels.cite_order))


if __name__ == "__main__":
    sys.exit(main())
