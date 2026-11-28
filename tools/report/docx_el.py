import re
def split_body(xml):
    """Trả về (đầu, [phần tử cấp cao nhất của body], đuôi)."""
    b0 = xml.index('<w:body>') + len('<w:body>'); b1 = xml.rindex('</w:body>')
    body, els, i = xml[b0:b1], [], 0
    while i < len(body):
        if body.startswith('<w:tbl>', i):
            d, j = 0, i
            while True:
                m = re.compile(r'<w:tbl>|</w:tbl>').search(body, j)
                d += 1 if m.group() == '<w:tbl>' else -1; j = m.end()
                if d == 0: break
            els.append(body[i:j]); i = j
        elif re.match(r'<w:p[ >/]', body[i:i+5]):
            if body[i:].split('>', 1)[0].endswith('/'):
                j = body.index('>', i) + 1
            else:
                j = body.index('</w:p>', i) + 6
            els.append(body[i:j]); i = j
        elif body.startswith('<w:sectPr', i):
            j = body.index('</w:sectPr>', i) + len('</w:sectPr>'); els.append(body[i:j]); i = j
        else:
            j = body.index('<', i + 1); els.append(body[i:j]); i = j
    return xml[:b0], els, xml[b1:]
def text(el): return ''.join(re.findall(r'<w:t(?: [^>]*)?>([^<]*)</w:t>', el))
