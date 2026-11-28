"""Hàm dựng XML cho docx (tách từ update_report.py)."""
import re
from html import unescape
from docx_el import split_body, text

def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def strip_ids(e):
    e = re.sub(r' w14:(paraId|textId)="[^"]*"', "", e)
    return re.sub(r'<w:bookmark(Start|End)[^>]*/>|<w:proofErr[^>]*/>', "", e)
def add_bold(rpr):
    if "<w:b/>" in rpr: return rpr
    m = re.match(r'((?:<w:rStyle[^>]*/>)?(?:<w:rFonts[^>]*/>)?)', rpr)
    return rpr[:m.end()] + "<w:b/><w:bCs/>" + rpr[m.end():]
def para(tpl, s, strip_bold=True):
    """Dựng đoạn mới theo định dạng của tpl; **...** là chữ đậm."""
    tpl = strip_ids(tpl)
    otag = re.match(r'<w:p[^>]*>', tpl).group()
    ppr = re.search(r'<w:pPr>.*?</w:pPr>', tpl, re.S)
    rest = tpl[ppr.end():] if ppr else tpl[len(otag):]
    m = re.search(r'<w:r(?: [^>]*)?>(?:<w:rPr>(.*?)</w:rPr>)?', rest, re.S)
    base = (m.group(1) or "") if m else ""
    if strip_bold: base = base.replace("<w:b/>", "").replace("<w:bCs/>", "")
    runs = ""
    for k, part in enumerate(re.split(r"\*\*", s)):
        if not part: continue
        rp = add_bold(base) if k % 2 else base
        runs += f'<w:r>{"<w:rPr>" + rp + "</w:rPr>" if rp else ""}<w:t xml:space="preserve">{esc(part)}</w:t></w:r>'
    return otag + (ppr.group() if ppr else "") + runs + "</w:p>"
def rows_of(tbl): return re.findall(r'<w:tr[ >].*?</w:tr>', tbl, re.S)
def set_row(row, texts):
    tcs = re.findall(r'<w:tc>.*?</w:tc>', row, re.S)
    assert len(tcs) == len(texts), (len(tcs), texts)
    row = strip_ids(row)
    for tc, t in zip(re.findall(r'<w:tc>.*?</w:tc>', row, re.S), texts):
        p = re.search(r'<w:p[ >].*?</w:p>', tc, re.S).group()
        row = row.replace(tc, tc.replace(p, para(p, t, strip_bold=False)), 1)
    return row
def shade(row, on):
    row = re.sub(r'<w:shd [^>]*/>', "", row)
    if not on: return row
    def f(m):
        tcpr = m.group()
        k = tcpr.index("</w:tcBorders>") + 14 if "</w:tcBorders>" in tcpr else re.search(r'<w:tcW[^>]*/>', tcpr).end()
        return tcpr[:k] + '<w:shd w:val="clear" w:color="auto" w:fill="F7F9FC"/>' + tcpr[k:]
    return re.sub(r'<w:tcPr>.*?</w:tcPr>', f, row, flags=re.S)
def table(tpl, header, data):
    rs = rows_of(tpl)
    pre = tpl[:tpl.index(rs[0])]
    body = set_row(rs[0], header) + "".join(shade(set_row(rs[1], r), i % 2 == 1) for i, r in enumerate(data))
    return pre + body + "</w:tbl>"
def insert_rows(tbl, before_text, data):
    rs = rows_of(tbl)
    k = next(i for i, r in enumerate(rs) if text(r).startswith(before_text))
    new_rs = rs[:k] + [set_row(rs[k], r) for r in data] + rs[k:]
    new_rs = [new_rs[0]] + [shade(r, i % 2 == 1) for i, r in enumerate(new_rs[1:])]
    pre, post = tbl[:tbl.index(rs[0])], tbl[tbl.rindex(rs[-1]) + len(rs[-1]):]
    return pre + "".join(new_rs) + post


def find(els, s, start=0, kind="p"):
    for i in range(start, len(els)):
        if els[i].startswith("<w:tbl" if kind == "t" else "<w:p") and 'w:val="TOC' not in els[i] and s in text(els[i]):
            return i
    raise KeyError(s)

def ptext(el): return unescape(text(el))

def retext(el, old, new):
    """Thay một đoạn chữ trong đoạn văn KHÔNG có chữ đậm (dựng lại toàn đoạn)."""
    t = ptext(el); assert old in t, (old, t); assert "<w:b/>" not in el
    return para(el, t.replace(old, new))

def append_run(el, s):
    """Thêm chữ vào cuối đoạn, giữ định dạng có sẵn (dùng run cuối, bỏ đậm)."""
    rprs = re.findall(r'<w:r(?: [^>]*)?>(?:<w:rPr>(.*?)</w:rPr>)?<w:t', el, re.S)
    base = (rprs[-1] or "").replace("<w:b/>", "").replace("<w:bCs/>", "") if rprs else ""
    run = f'<w:r>{"<w:rPr>" + base + "</w:rPr>" if base else ""}<w:t xml:space="preserve">{esc(s)}</w:t></w:r>'
    k = el.rindex("</w:p>")
    return el[:k] + run + el[k:]


def markup(el):
    """Chữ của đoạn văn, phần đậm bọc trong **...** (để sửa chữ mà vẫn giữ chữ đậm)."""
    out = ""
    for m in re.finditer(r'<w:r(?: [^>]*)?>(.*?)</w:r>', el, re.S):
        r = m.group(1)
        ts = "".join(unescape(x) for x in re.findall(r'<w:t(?: [^>]*)?>([^<]*)</w:t>', r))
        if not ts:
            continue
        rpr = re.search(r'<w:rPr>(.*?)</w:rPr>', r, re.S)
        out += f"**{ts}**" if rpr and "<w:b/>" in rpr.group(1) else ts
    return out.replace("****", "")


def rewrite(el, pairs):
    """Thay lần lượt (cũ, mới) trên markup rồi dựng lại đoạn; báo lỗi nếu không tìm thấy chữ cũ."""
    s = markup(el)
    for old, new in pairs:
        assert old in s, (old, s)
        s = s.replace(old, new)
    return para(el, s)


def fill_rows(tbl, data):
    """Ghi lại chữ của mọi dòng dữ liệu (giữ nguyên dòng tiêu đề và định dạng); số dòng phải khớp."""
    rs = rows_of(tbl)
    assert len(rs) - 1 == len(data), (len(rs) - 1, len(data))
    for r, d in zip(rs[1:], data):
        tbl = tbl.replace(r, set_row(r, d), 1)
    return tbl
