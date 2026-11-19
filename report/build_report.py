"""Build report/grasp-something_report.odt from the template "Report format.odt" (its styles are
reused) and the figures / GIFs in report/media/ (made by report/scripts/*.py).

    python report/build_report.py
"""
from __future__ import annotations

import os
import re
import zipfile
from xml.sax.saxutils import escape

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = os.path.join(ROOT, "Report format.odt")
MEDIA = os.path.join(HERE, "media")
OUT = os.path.join(HERE, "grasp-something_report.odt")
PAGE_W = 6.9          # usable width for figures [in]

# ----------------------------------------------------------------------------- inline markup
EXTRA_STYLES = ('<style:style style:name="TCODE" style:family="text"><style:text-properties '
                'style:font-name="Liberation Mono" fo:font-size="8.5pt" fo:background-color="#f1f3f6"/></style:style>'
                '<style:style style:name="RTROW" style:family="table-row"><style:table-row-properties '
                'fo:keep-together="always"/></style:style>')


def inline(t):
    """**bold**, `code`, and line breaks (\\n) -> ODF spans."""
    out = []
    for part in re.split(r"(\*\*.+?\*\*|`.+?`)", t):
        if part.startswith("**") and part.endswith("**"):
            out.append(f'<text:span text:style-name="T1">{escape(part[2:-2])}</text:span>')
        elif part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(f'<text:span text:style-name="TCODE">{escape(part[1:-1])}</text:span>')
        else:
            out.append(escape(part))
    return "".join(out).replace("\n", "<text:line-break/>")


def code_text(t):
    lines = []
    for ln in t.split("\n"):
        ln = escape(ln)
        ln = re.sub(r"  +", lambda m: f'<text:s text:c="{len(m.group(0))}"/>', ln)
        lines.append(ln)
    return "<text:line-break/>".join(lines)


# ----------------------------------------------------------------------------- document builder
class Doc:
    def __init__(self):
        self.body, self.pics, self.col_styles = [], [], []
        self.n_fig = self.n_tab = 0
        self.keys = {}                   # figure label -> number, for "{fig:label}" in the text

    def title(self, t):
        self.body.append(f'<text:h text:style-name="P19" text:outline-level="1">{inline(t)}</text:h>')

    def meta(self, t):
        self.body.append(f'<text:p text:style-name="P8">{inline(t)}</text:p>')

    def part(self, t, first=False):
        st = "P17" if first else "P20"
        self.body.append(f'<text:h text:style-name="{st}" text:outline-level="1">{inline(t)}</text:h>')

    def h2(self, t):
        self.body.append(f'<text:h text:style-name="P10" text:outline-level="2">{inline(t)}</text:h>')

    def h3(self, t):
        self.body.append(f'<text:h text:style-name="P11" text:outline-level="3">{inline(t)}</text:h>')

    def p(self, t):
        self.body.append(f'<text:p text:style-name="P14">{inline(t)}</text:p>')

    def key(self, t):                     # highlighted "key point" paragraph
        self.body.append(f'<text:p text:style-name="P7">{inline(t)}</text:p>')

    def warn(self, t):
        self.body.append(f'<text:p text:style-name="P9">{inline(t)}</text:p>')

    def src(self, t):                     # "Nguồn:" line
        self.body.append(f'<text:p text:style-name="P14"><text:span text:style-name="T1">Nguồn: </text:span>'
                         f'{inline(t)}</text:p>')

    def bullets(self, items):
        li = "".join(f'<text:list-item><text:p text:style-name="P28">{inline(i)}</text:p></text:list-item>' for i in items)
        self.body.append(f'<text:list text:style-name="L1">{li}</text:list>')

    def numbers(self, items):
        li = "".join(f'<text:list-item><text:p text:style-name="P29">{inline(i)}</text:p></text:list-item>' for i in items)
        self.body.append(f'<text:list text:style-name="L2">{li}</text:list>')

    def code(self, t):
        self.body.append(f'<text:p text:style-name="P18">{code_text(t)}</text:p>')

    def _image(self, fn, width):
        path = os.path.join(MEDIA, fn)
        w, h = Image.open(path).size
        width = min(width, PAGE_W)
        height = width * h / w
        ext = os.path.splitext(fn)[1].lower()
        name = f"Pictures/{len(self.pics):03d}_{fn}"
        self.pics.append((name, path, "image/gif" if ext == ".gif" else "image/png"))
        return (f'<draw:frame draw:style-name="fr2" draw:name="img{len(self.pics)}" text:anchor-type="as-char" '
                f'svg:width="{width:.3f}in" svg:height="{height:.3f}in" draw:z-index="0"><draw:image '
                f'xlink:href="{name}" xlink:type="simple" xlink:show="embed" xlink:actuate="onLoad" '
                f'draw:mime-type="{self.pics[-1][2]}"/></draw:frame>')

    def fig(self, fn, caption, width=PAGE_W, strip=None, strip_width=None, key=None):
        """Figure (PNG or animated GIF); strip = PNG with the GIF's key frames, shown under it (print).
        key: label to cite it in the text as {fig:key}."""
        self.n_fig += 1
        self.keys[key or fn] = self.n_fig
        self.body.append(f'<text:p text:style-name="P3">{self._image(fn, width)}</text:p>')
        if strip:
            self.body.append(f'<text:p text:style-name="P3">{self._image(strip, strip_width or width)}</text:p>')
        cap = caption + (" (Ảnh động GIF: mở bằng LibreOffice để xem chạy; dải bên dưới là các khung hình chính.)"
                         if fn.endswith(".gif") and strip else "")
        self.body.append(f'<text:p text:style-name="P5"><text:span text:style-name="T1">Hình {self.n_fig}:</text:span> '
                         f'{inline(cap)}</text:p>')

    def table(self, caption, header, rows, widths):
        self.n_tab += 1
        k = self.n_tab
        tot = sum(widths)
        cols = ""
        for i, w_ in enumerate(widths):
            sn = f"RT{k}.C{i}"
            self.col_styles.append(f'<style:style style:name="{sn}" style:family="table-column"><style:table-column-'
                                   f'properties style:column-width="{7.0 * w_ / tot:.3f}in"/></style:style>')
            cols += f'<table:table-column table:style-name="{sn}"/>'

        def row(cells, head=False):
            st, ps = ("Bang1.A1", "P13") if head else ("Bang1.A2", "P12")
            return '<table:table-row table:style-name="RTROW">' + "".join(
                f'<table:table-cell table:style-name="{st}" office:value-type="string"><text:p text:style-name="{ps}">'
                f'{inline(str(c))}</text:p></table:table-cell>' for c in cells) + "</table:table-row>"
        self.body.append(f'<text:p text:style-name="P4"><text:span text:style-name="T1">Bảng {k}:</text:span> '
                         f'{inline(caption)}</text:p>')
        self.body.append(f'<table:table table:name="Bang{k}" table:style-name="Bang1">{cols}<table:table-header-rows>'
                         f'{row(header, True)}</table:table-header-rows>' + "".join(row(r) for r in rows) +
                         '</table:table>')

    # ------------------------------------------------------------------------- write
    def save(self, path=OUT):
        zin = zipfile.ZipFile(TEMPLATE)
        content = zin.read("content.xml").decode()
        a = content.index("<office:text")
        a = content.index(">", a) + 1
        b = content.index("</office:text>")
        # keep the template's leading sequence declarations, drop its body text
        head = content[:a]
        m = re.match(r"\s*(<text:sequence-decls>.*?</text:sequence-decls>)", content[a:b], re.S)
        seq = m.group(1) if m else ""
        head = head.replace("</office:automatic-styles>", EXTRA_STYLES + "".join(self.col_styles) +
                            "</office:automatic-styles>")
        body = re.sub(r"\{fig:([^}]+)\}", lambda m_: f"Hình {self.keys[m_.group(1)]}", "".join(self.body))
        new_content = head + seq + body + content[b:]
        manifest = zin.read("META-INF/manifest.xml").decode()
        manifest = re.sub(r'\s*<manifest:file-entry manifest:full-path="Pictures/[^"]*"[^>]*/>', "", manifest)
        manifest = manifest.replace("</manifest:manifest>", "".join(
            f' <manifest:file-entry manifest:full-path="{n}" manifest:media-type="{mt}"/>\n' for n, _, mt in self.pics)
            + "</manifest:manifest>")
        with zipfile.ZipFile(path, "w") as zout:
            zout.writestr(zipfile.ZipInfo("mimetype"), zin.read("mimetype"), compress_type=zipfile.ZIP_STORED)
            for item in zin.infolist():
                if item.filename in ("mimetype", "content.xml", "META-INF/manifest.xml") or \
                        item.filename.startswith("Pictures/"):
                    continue
                zout.writestr(item, zin.read(item.filename), compress_type=zipfile.ZIP_DEFLATED)
            zout.writestr("content.xml", new_content, compress_type=zipfile.ZIP_DEFLATED)
            zout.writestr("META-INF/manifest.xml", manifest, compress_type=zipfile.ZIP_DEFLATED)
            for n, src, _ in self.pics:
                zout.write(src, n, compress_type=zipfile.ZIP_STORED)
        print(f"wrote {path}: {self.n_fig} figures, {self.n_tab} tables, "
              f"{os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    from report_content import write
    d = Doc()
    write(d)
    d.save()
