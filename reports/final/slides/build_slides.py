# -*- coding: utf-8 -*-
"""Build ScoliosisGait_slides.pptx (AIMI final project).

Usage:  python build_slides.py      (needs python-pptx; run make_spoken.py first if the script changed)
Style (masters, layouts, cover, outline boxes, drawing helpers) comes from the shared base deck.
Every chart is drawn as shapes from the result files in reports/ and data_extra.json, then rendered with
LibreOffice and placed as one picture, so it looks the same in every program (needs LibreOffice and pymupdf).
Set SLIDE_SHAPES=1 to keep the editable shapes instead.
Speaker notes are taken from ScoliosisGait_script_EN_spoken.md.
"""
import datetime
import copy, csv, io, json, math, os, re, statistics as st, subprocess, tempfile
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.util import Emu

HERE = os.path.dirname(os.path.abspath(__file__))
METHOD = 'ScoliosisGait'
OUT = os.path.join(HERE, METHOD + '_slides.pptx')
# Style source (read only). Only its masters, layouts and first two slides are used, so the finished
# deck works as its own base: without the original file, or to use another one, set SLIDE_BASE.
BASE = os.environ.get('SLIDE_BASE') or r'C:\Papers\候選論文\NeuroFlow\NeuroFlow_slides.pptx'
if not os.path.exists(BASE):
    BASE = OUT
REP = os.path.normpath(os.path.join(HERE, '..', '..'))
NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')
RED, GREY, DARK, LIGHT = 'B23B2E', 'A6A6A6', '595959', 'BFBFBF'
BLUE, GREEN = '4F81BD', '70AD47'          # real gait, synthetic body
I = 914400
SECTIONS = ['Introduction', 'Method', 'Experiments', 'Conclusion', 'Discussion']
_id = [2000]


def nid():
    _id[0] += 1
    return _id[0]


def esc(t):
    return t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def runs(text, sz, font='+mj-lt', color=None, bold=None, italic=None):
    """Markup: **red**, _{subscript}, ^{superscript}."""
    out, red = [], False
    for part in re.split(r'(\*\*|_\{[^}]*\}|\^\{[^}]*\})', text):
        if part == '**':
            red = not red
            continue
        if not part:
            continue
        base = ''
        if part.startswith('_{'):
            base, part = ' baseline="-25000"', part[2:-1]
        elif part.startswith('^{'):
            base, part = ' baseline="30000"', part[2:-1]
        c = RED if red else color
        fill = f'<a:solidFill><a:srgbClr val="{c}"/></a:solidFill>' if c else ''
        b = '' if bold is None else f' b="{int(bold)}"'
        it = '' if italic is None else f' i="{int(italic)}"'
        out.append(f'<a:r><a:rPr sz="{sz}"{b}{it} lang="en-US"{base}>{fill}'
                   f'<a:latin typeface="{font}"/></a:rPr><a:t>{esc(part)}</a:t></a:r>')
    return ''.join(out)


def el(xml):
    return etree.fromstring(xml.replace('<p:', '<p:', 1).replace('>', f' {NS}>', 1))


def xfrm(x, y, w, h):
    return (f'<a:xfrm><a:off x="{int(x*I)}" y="{int(y*I)}"/>'
            f'<a:ext cx="{int(w*I)}" cy="{int(h*I)}"/></a:xfrm>')


def textbox(sl, x, y, w, h, paras, sz=2000, font='+mj-lt', color='000000', align='l',
            gap=600, inset=True, bold=None, italic=None, anchor=None):
    ps = []
    for i, t in enumerate(paras):
        ps.append(f'<a:p><a:pPr algn="{align}"><a:spcBef><a:spcPts val="{0 if i == 0 else gap}"/>'
                  f'</a:spcBef></a:pPr>{runs(t, sz, font, color, bold, italic)}</a:p>')
    ins = ' lIns="0" rIns="0" tIns="0" bIns="0"' if not inset else ' lIns="0" tIns="0"'
    anc = f' anchor="{anchor}"' if anchor else ''
    n = nid()
    sl.shapes._spTree.append(el(
        f'<p:sp><p:nvSpPr><p:cNvPr id="{n}" name="TextBox {n}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr>{xfrm(x, y, w, h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square"{ins}{anc}><a:spAutoFit/></a:bodyPr><a:lstStyle/>'
        f'{"".join(ps)}</p:txBody></p:sp>'))


def box(sl, x, y, w, h, lines, fill='E4EAF1', line='5B7492', sz=1300, shape='roundRect',
        color='000000', bold=False):
    ps = ''.join(f'<a:p><a:pPr algn="ctr"/>{runs(t, sz, "Times New Roman", color, bold)}</a:p>' for t in lines) or '<a:p/>'
    geom = ('<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val 10000"/></a:avLst></a:prstGeom>'
            if shape == 'roundRect' else f'<a:prstGeom prst="{shape}"><a:avLst/></a:prstGeom>')
    n = nid()
    sl.shapes._spTree.append(el(
        f'<p:sp><p:nvSpPr><p:cNvPr id="{n}" name="Shape {n}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr>{xfrm(x, y, w, h)}{geom}<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
        f'<a:ln w="15875"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln><a:effectLst/></p:spPr>'
        f'<p:txBody><a:bodyPr rtlCol="0" anchor="ctr" wrap="square" lIns="27432" rIns="27432" tIns="0" bIns="0"/>'
        f'<a:lstStyle/>{ps}</p:txBody></p:sp>'))


def line(sl, x1, y1, x2, y2, color='7F7F7F', w=19050, arrow=True, dash=False, both=False):
    x, y, cx, cy = min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)
    flip = (' flipH="1"' if x2 < x1 else '') + (' flipV="1"' if y2 < y1 else '')
    n = nid()
    sl.shapes._spTree.append(el(
        f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{n}" name="Connector {n}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
        f'<p:spPr><a:xfrm{flip}><a:off x="{int(x*I)}" y="{int(y*I)}"/><a:ext cx="{int(cx*I)}" cy="{int(cy*I)}"/></a:xfrm>'
        f'<a:prstGeom prst="line"><a:avLst/></a:prstGeom><a:ln w="{w}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
        f'{"<a:prstDash val=\"dash\"/>" if dash else ""}{"<a:headEnd type=\"triangle\"/>" if both else ""}'
        f'{"<a:tailEnd type=\"triangle\"/>" if arrow else ""}</a:ln></p:spPr></p:cxnSp>'))


def nav(sl, current):
    names = SECTIONS + (['Appendix'] if current == 'Appendix' else [])
    rs = []
    for i, s in enumerate(names):
        if i:
            rs.append(runs('      ', 1400, 'Times New Roman', GREY))
        rs.append(runs(s, 1400, 'Times New Roman', RED if s == current else GREY, bold=(s == current)))
    n = nid()
    sl.shapes._spTree.append(el(
        f'<p:sp><p:nvSpPr><p:cNvPr id="{n}" name="Nav {n}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="841248" y="109728"/><a:ext cx="10515600" cy="274320"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
        f'<p:txBody><a:bodyPr wrap="none" lIns="0" rIns="0" tIns="0" bIns="0"><a:spAutoFit/></a:bodyPr><a:lstStyle/>'
        f'<a:p>{"".join(rs)}</a:p></p:txBody></p:sp>'))
    line(sl, 0.92, 0.48, 12.42, 0.48, color='D9D9D9', w=9525, arrow=False)


def sldnum(sl, num):
    idx = [ph.placeholder_format.idx for ph in sl.slide_layout.placeholders
           if 'SLIDE_NUMBER' in str(ph.placeholder_format.type)][0]
    for sh in list(sl.shapes):
        if sh.is_placeholder and 'SLIDE_NUMBER' in str(sh.placeholder_format.type):
            sh._element.getparent().remove(sh._element)
    n = nid()
    sl.shapes._spTree.append(el(
        f'<p:sp><p:nvSpPr><p:cNvPr id="{n}" name="Slide Number Placeholder"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
        f'<p:nvPr><p:ph type="sldNum" sz="quarter" idx="{idx}"/></p:nvPr></p:nvSpPr><p:spPr/>'
        f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:fld id="{{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}}" type="slidenum">'
        f'<a:rPr lang="en-US"/><a:t>{num}</a:t></a:fld><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>'))


def set_title(sl, text):
    tx = sl.shapes.title._element.find('{http://schemas.openxmlformats.org/presentationml/2006/main}txBody')
    for p in tx.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}p'):
        tx.remove(p)
    tx.append(etree.fromstring(f'<a:p {NS}>{runs(text, 3200)}</a:p>'))


def set_body(sl, items, x=None, y=None, w=None, h=None, sz=2200, sub=1800, gap=1000):
    """items: list of str (level 0) or (1, str) for level 1."""
    sp = [s for s in sl.placeholders if s.placeholder_format.idx == 1][0]._element
    P = '{http://schemas.openxmlformats.org/presentationml/2006/main}'
    old = sp.find(P + 'txBody')
    ps = []
    for i, it in enumerate(items):
        lvl, t = (it if isinstance(it, tuple) else (0, it))
        if lvl:
            ps.append(f'<a:p><a:pPr lvl="1"/>{runs(t, sub)}</a:p>')
        else:
            sb = '' if i == 0 else f'<a:spcBef><a:spcPts val="{gap}"/></a:spcBef>'
            ps.append(f'<a:p><a:pPr>{sb}</a:pPr>{runs(t, sz)}</a:p>')
    new = etree.fromstring(f'<p:txBody {NS}><a:bodyPr wrap="square"><a:noAutofit/></a:bodyPr><a:lstStyle/>{"".join(ps)}</p:txBody>')
    sp.replace(old, new)
    if x is not None:
        spPr = sp.find(P + 'spPr')
        for c in list(spPr):
            spPr.remove(c)
        spPr.append(etree.fromstring(f'<a:xfrm xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                                     f'<a:off x="{int(x*I)}" y="{int(y*I)}"/><a:ext cx="{int(w*I)}" cy="{int(h*I)}"/></a:xfrm>'))


def table(sl, x, y, widths, rows, sz=1600, rowh=0.36, header_rows=1, bold_rows=(), spans=None, rules=(), left=(0,)):
    """rows: list of lists of str (markup allowed). spans: {(r, c): n} gridSpan on header cells.
    rules: row indices that get a thin rule above. left: columns that are left-aligned."""
    spans = spans or {}
    nrow = len(rows)

    def ln(tag, w):
        if not w:
            return f'<a:{tag} w="0"><a:noFill/></a:{tag}>'
        return (f'<a:{tag} w="{w}" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:srgbClr val="000000"/></a:solidFill>'
                f'<a:prstDash val="solid"/></a:{tag}>')

    trs = []
    for r, row in enumerate(rows):
        top = 19050 if r == 0 else (9525 if r in rules else 0)
        bot = 19050 if r == nrow - 1 else (12700 if r == header_rows - 1 else 0)
        tcs, skip = [], 0
        for c, t in enumerate(row):
            if skip:
                skip -= 1
                tcs.append('<a:tc hMerge="1"><a:txBody><a:bodyPr/><a:lstStyle/><a:p/></a:txBody><a:tcPr/></a:tc>')
                continue
            gs = spans.get((r, c), 1)
            skip = gs - 1
            al = 'l' if c in left else 'ctr'
            b = r < header_rows or r in bold_rows
            # a spanning header gets its own thin rule underneath
            cb = 9525 if (gs > 1) else bot
            tcs.append(
                f'<a:tc{f" gridSpan=\"{gs}\"" if gs > 1 else ""}><a:txBody><a:bodyPr wrap="square"/><a:lstStyle/>'
                f'<a:p><a:pPr algn="{al}"/>{runs(t, sz, "Times New Roman", "000000", bold=b)}</a:p></a:txBody>'
                f'<a:tcPr marL="54864" marR="54864" marT="27432" marB="27432" anchor="ctr">'
                f'{ln("lnL", 0)}{ln("lnR", 0)}{ln("lnT", top)}{ln("lnB", cb)}<a:noFill/></a:tcPr></a:tc>')
        trs.append(f'<a:tr h="{int(rowh*I)}">{"".join(tcs)}</a:tr>')
    grid = ''.join(f'<a:gridCol w="{int(w*I)}"/>' for w in widths)
    n = nid()
    sl.shapes._spTree.append(el(
        f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{n}" name="Table {n}"/><p:cNvGraphicFramePr>'
        f'<a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
        f'<p:xfrm><a:off x="{int(x*I)}" y="{int(y*I)}"/><a:ext cx="{int(sum(widths)*I)}" cy="{int(rowh*nrow*I)}"/></p:xfrm>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl>'
        f'<a:tblPr firstRow="0" bandRow="0" firstCol="0" lastRow="0" lastCol="0" bandCol="0">'
        f'<a:tableStyleId>{{2D5ABB26-0587-4C30-8999-92F81FD0307C}}</a:tableStyleId></a:tblPr>'
        f'<a:tblGrid>{grid}</a:tblGrid>{"".join(trs)}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>'))


def label(sl, x, y, w, head, rest, sz=1600):
    n = nid()
    sl.shapes._spTree.append(el(
        f'<p:sp><p:nvSpPr><p:cNvPr id="{n}" name="Label {n}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr>{xfrm(x, y, w, 0.3)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square" lIns="0" rIns="0" tIns="0" bIns="0"><a:spAutoFit/></a:bodyPr><a:lstStyle/>'
        f'<a:p><a:pPr algn="l"/>{runs(head, sz, "Times New Roman", "000000", bold=True)}'
        f'{runs("   " + rest, sz, "Times New Roman", "222222")}</a:p></p:txBody></p:sp>'))


def footnote(sl, text):
    """Small print: on the content margin, same typeface as the body, grey."""
    textbox(sl, 0.92, 6.56, 11.5, 0.22, [text], sz=1200, font='Times New Roman', inset=False, color='595959')


# ---------------------------------------------------------------- diagrams
def small(sl, x, y, w, text, sz=1300, align='l', color='222222', bold=None, italic=None):
    textbox(sl, x, y, w, 0.3, [text], sz=sz, font='Times New Roman', align=align, inset=False,
            color=color, bold=bold, italic=italic)


def question(sl, text):
    """The key question of a discussion slide, directly under the title."""
    textbox(sl, 0.92, 1.98, 11.5, 0.4, [text], sz=2200, font='Times New Roman', inset=False, color=RED)


def points(sl, y, items, sz=1700, gap=500):
    """One text box of (bold head, text) paragraphs, so that wrapping never makes them collide."""
    ps = ''.join(f'<a:p><a:pPr algn="l"><a:spcBef><a:spcPts val="{gap if i else 0}"/></a:spcBef></a:pPr>'
                 f'{runs(h, sz, "Times New Roman", "000000", bold=True)}{runs("   " + t, sz, "Times New Roman", "222222")}</a:p>'
                 for i, (h, t) in enumerate(items))
    n = nid()
    sl.shapes._spTree.append(el(
        f'<p:sp><p:nvSpPr><p:cNvPr id="{n}" name="Points {n}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr>{xfrm(0.92, y, 11.5, 1.5)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square" lIns="0" rIns="0" tIns="0" bIns="0"><a:spAutoFit/></a:bodyPr><a:lstStyle/>{ps}</p:txBody></p:sp>'))


def poly(sl, pts, color='404040', w=19050, dash=False, arrow=False, fill=None):
    """One free-form path through pts (inches). Used for computed curves and trajectories."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, y0 = min(xs), min(ys)
    W, H = max(int((max(xs) - x0) * I), 1), max(int((max(ys) - y0) * I), 1)
    pt = lambda p: f'<a:pt x="{int((p[0] - x0) * I)}" y="{int((p[1] - y0) * I)}"/>'
    segs = ''.join(f'<a:lnTo>{pt(p)}</a:lnTo>' for p in pts[1:])
    nf = '' if fill else ' fill="none"'
    path = f'<a:path w="{W}" h="{H}"{nf}><a:moveTo>{pt(pts[0])}</a:moveTo>{segs}{"<a:close/>" if fill else ""}</a:path>'
    fx = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else '<a:noFill/>'
    n = nid()
    sl.shapes._spTree.append(el(
        f'<p:sp><p:nvSpPr><p:cNvPr id="{n}" name="Curve {n}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{int(x0*I)}" y="{int(y0*I)}"/><a:ext cx="{W}" cy="{H}"/></a:xfrm>'
        f'<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="0" t="0" r="r" b="b"/>'
        f'<a:pathLst>{path}</a:pathLst></a:custGeom>{fx}'
        f'<a:ln w="{w}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
        f'{"<a:prstDash val=\"dash\"/>" if dash else ""}<a:round/>{"<a:tailEnd type=\"triangle\"/>" if arrow else ""}</a:ln></p:spPr></p:sp>'))


def dot(sl, x, y, d=0.12, fill='FFFFFF', ln='404040'):
    box(sl, x - d / 2, y - d / 2, d, d, [], fill=fill, line=ln, shape='ellipse')


# ---------------------------------------------------------------- notes
def load_notes():
    # the read-aloud version (numbers and symbols spelled out) if there is one, else the normal script
    path = os.path.join(HERE, METHOD + '_script_EN_spoken.md')
    if not os.path.exists(path):
        path = os.path.join(HERE, METHOD + '_script_EN.md')
    if not os.path.exists(path):
        return {}
    s = open(path, encoding='utf-8').read()
    notes, cur = {}, None
    for l in s.split('\n'):
        m = re.match(r'## (?:Slide|Appendix \(Slide) (\d+)', l)
        if m:
            cur = int(m.group(1))
            notes[cur] = []
        elif cur and not l.startswith('>'):
            notes[cur].append(l.replace('**', '').replace('`', '').rstrip())
    return {k: re.sub(r'\n{3,}', '\n\n', '\n'.join(v)).strip() for k, v in notes.items()}


# ---------------------------------------------------------------- build
prs = Presentation(BASE)
L = {l.name: l for l in prs.slide_layouts}
BODY, TITLE_ONLY = L['標題及內容'], L['只有標題']
# second-level bullets: a dash instead of the template's triangle, so the two levels look different
_A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
for _root in [prs.slide_master._element] + [l._element for l in prs.slide_layouts]:
    for _lv in _root.iter(_A + 'lvl2pPr'):
        _bu = _lv.find(_A + 'buChar')
        if _bu is not None and _bu.get('char') == '▸':
            _bu.set('char', '–')
            _ft = _lv.find(_A + 'buFont')
            if _ft is not None:
                _ft.attrib.clear()
                _ft.set('typeface', 'Arial Black')   # a heavy dash; the Times one is too thin to see
            _cl = _lv.find(_A + 'buClr/' + _A + 'schemeClr')
            if _cl is not None:
                _cl.set('val', 'accent1')   # same as level 1; the template's lighter blue is too faint for a dash
old = list(prs.slides)
NOTES = load_notes()
count = [2]
A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'


# ---------------------------------------------------------------- data
def rows(path):
    return list(csv.DictReader(open(os.path.join(REP, path), encoding='utf-8-sig')))


EXTRA = json.load(open(os.path.join(HERE, 'data_extra.json'), encoding='utf-8'))
RUNS = rows('a/REP-01/runs.csv')
for _m, _k in (('E4', 'E4_seed0_test'), ('E7_neg', 'E7_negative_seed0_test')):
    _c = EXTRA[_k]['confusion_matrix']
    RUNS.append({'model': _m, 'seed': '0', 'macro_f1': EXTRA[_k]['macro_f1'], 'accuracy': EXTRA[_k]['accuracy'],
                 **{'recall_' + n: _c[i][i] / sum(_c[i]) for i, n in enumerate(('negative', 'neutral', 'positive'))},
                 **{f'cm{i}{j}': _c[i][j] for i in range(3) for j in range(3)}})


def vals(model, col):
    return [100 * float(r[col]) for r in sorted(RUNS, key=lambda r: int(r['seed'])) if r['model'] == model]


def mean(v):
    return sum(v) / len(v)


def sd(v):
    return st.stdev(v) if len(v) > 1 else 0


def pm(model, col, d=1):
    v = vals(model, col)
    return f'{mean(v):.{d}f}' + (f' ± {sd(v):.{d}f}' if len(v) > 1 else '')


def cms(model):
    return [[[int(float(r[f'cm{i}{j}'])) for j in range(3)] for i in range(3)] for r in RUNS if r['model'] == model]


CON = {(r['contrast'].replace('HYB02_', '').replace('HYB02', 'HYB'), r['pooling']): r for r in rows('a/REP-02/contrasts.csv')}


def sg(v, d=2):
    v = round(float(v), d) + 0.0
    return ('+' if v > 0 else '−' if v < 0 else '') + f'{abs(v):.{d}f}'


# ---------------------------------------------------------------- pictures
PICTURES = []


class picture:
    """Everything drawn inside the with-block becomes one picture of the area (x, y, w, h), in inches."""
    def __init__(self, sl, x, y, w, h, alt):
        self.sl, self.box, self.alt = sl, (x, y, w, h), alt

    def __enter__(self):
        self.n = len(self.sl.shapes._spTree)

    def __exit__(self, *exc):
        if not exc[0]:
            PICTURES.append((self.sl, list(self.sl.shapes._spTree)[self.n:], self.box, self.alt))


def render_pictures(dpi=300):
    import pymupdf
    tmp = Presentation()
    tmp.slide_width, tmp.slide_height = prs.slide_width, prs.slide_height
    for _, els, _, _ in PICTURES:
        tree = tmp.slides.add_slide(tmp.slide_layouts[6]).shapes._spTree
        for e in els:
            tree.append(copy.deepcopy(e))
    with tempfile.TemporaryDirectory() as d:
        tmp.save(os.path.join(d, 'charts.pptx'))
        office = os.environ.get('SOFFICE') or r'C:\Program Files\LibreOffice\program\soffice.exe'
        subprocess.run([office, '--headless', '--convert-to', 'pdf', '--outdir', d, os.path.join(d, 'charts.pptx')],
                       check=True, capture_output=True, timeout=180)
        pdf = pymupdf.open(os.path.join(d, 'charts.pdf'))
        assert len(pdf) == len(PICTURES)
        for page, (sl, els, (x, y, w, h), alt) in zip(pdf, PICTURES):
            png = page.get_pixmap(dpi=dpi, clip=pymupdf.Rect(x * 72, y * 72, (x + w) * 72, (y + h) * 72)).tobytes('png')
            pic = sl.shapes.add_picture(io.BytesIO(png), *(Emu(int(v * I)) for v in (x, y, w, h)))
            pic._element.nvPicPr.cNvPr.set('descr', alt)
            pic._element.nvPicPr.cNvPr.set('id', str(nid()))
            pic.name = 'Chart'
            els[0].addprevious(pic._element)
            for e in els:
                e.getparent().remove(e)
        pdf.close()


# ---------------------------------------------------------------- charts
def axis(sl, x, y, w, h, lo, hi, step, unit='%', sz=1300):
    """Horizontal grid with value labels on the left. Returns value -> y."""
    Y = lambda v: y + h - (v - lo) / ((hi - lo) * 1.1) * h      # 10% headroom for the value labels
    v = lo
    while v <= hi + 1e-9:
        line(sl, x, Y(v), x + w, Y(v), color='404040' if v == lo else 'E3E3E3', w=9525, arrow=False)
        small(sl, x - 0.62, Y(v) - 0.11, 0.52, f'{v:g}{unit}', sz=sz, align='r', color='595959')
        v += step
    return Y


def errbar(sl, cx, y1, y2, c='404040'):
    line(sl, cx, y1, cx, y2, color=c, w=15875, arrow=False)
    for yy in (y1, y2):
        line(sl, cx - 0.07, yy, cx + 0.07, yy, color=c, w=15875, arrow=False)


def names(sl, x, y, slot, nm, hot=False):
    for k, t in enumerate(nm if isinstance(nm, (list, tuple)) else [nm]):
        small(sl, x, y + 0.24 * k, slot, t, sz=1400 if k == 0 else 1300, align='ctr',
              color=RED if hot else '000000' if k == 0 else '595959', bold=(k == 0))


def bars(sl, x, y, w, h, title, nms, v, err, lo, hi, step, unit, colors, fmt='{:.1f}'):
    small(sl, x - 0.5, y, w + 0.5, title, sz=1600, align='ctr', color='000000', bold=True)
    Y = axis(sl, x, y + 0.5, w, h - 1.05, lo, hi, step, unit)
    slot = w / len(v)
    for i, (nm, a) in enumerate(zip(nms, v)):
        bx, cx = x + i * slot + slot * 0.22, x + (i + 0.5) * slot
        box(sl, bx, Y(a), slot * 0.56, Y(lo) - Y(a), [], fill=colors[i], line=colors[i], shape='rect')
        top = Y(a)
        if err and err[i]:
            errbar(sl, cx, Y(a - err[i]), Y(a + err[i]))
            top = Y(a + err[i])
        small(sl, cx - 0.8, top - 0.29, 1.6, fmt.format(a) + unit, sz=1500, align='ctr', color='000000', bold=True)
        names(sl, x + i * slot, Y(lo) + 0.07, slot, nm)


def dots(sl, x, y, w, h, title, groups, lo, hi, step, ref=None, hot=None, colors=None):
    """One open dot per seed, a short bar for the mean, whiskers for the sample SD over seeds."""
    small(sl, x - 0.5, y, w + 0.5, title, sz=1600, align='ctr', color='000000', bold=True)
    Y = axis(sl, x, y + 0.5, w, h - 1.05, lo, hi, step)
    slot = w / len(groups)
    for i, (nm, v) in enumerate(groups):
        c = colors[i] if colors else RED if i == hot else DARK if i == ref else '8C8C8C'
        cx, m, s = x + (i + 0.5) * slot, mean(v), sd(v)
        if i == ref:
            line(sl, x, Y(m), x + w, Y(m), color=DARK, w=12700, arrow=False, dash=True)
        if s:
            errbar(sl, cx, Y(m - s), Y(m + s), c)
        line(sl, cx - 0.2, Y(m), cx + 0.2, Y(m), color=c, w=34925, arrow=False)
        for k, a in enumerate(v):
            dot(sl, cx + (k - (len(v) - 1) / 2) * 0.2, Y(a), 0.13, ln=c)
        small(sl, cx - 0.6, Y(max(max(v), m + s)) - 0.33, 1.2, f'{m:.1f}%', sz=1500, align='ctr', color=c if i in (hot, ref) else '000000', bold=True)
        names(sl, x + i * slot, Y(lo) + 0.07, slot, nm, hot=(i == hot))


def matrix(sl, x, y, s, title, m, counts=True, sz=1400):
    """Confusion matrix, rows = true class; shade = share of the row."""
    small(sl, x - 0.3, y, 3 * s + 0.6, title, sz=1600, align='ctr', color='000000', bold=True)
    small(sl, x, y + 0.32, 3 * s, 'Predicted', sz=1300, align='ctr', color='595959')
    for j, t in enumerate(('Neg', 'Neu', 'Pos')):
        small(sl, x + j * s, y + 0.56, s, t, sz=1300, align='ctr')
        small(sl, x - 0.62, y + 0.85 + j * s * 0.72 + s * 0.36 - 0.11, 0.52, t, sz=1300, align='r')
    for i in range(3):
        tot = sum(m[i])
        for j in range(3):
            f = m[i][j] / tot
            c = ''.join(f'{int(255 + (t - 255) * f):02X}' for t in (0x4A, 0x6A, 0x8F))
            tx = [f'{m[i][j]}'] if counts else [f'{100 * f:.1f}%']
            box(sl, x + j * s, y + 0.85 + i * s * 0.72, s, s * 0.72, tx, fill=c, line='D9D9D9', shape='rect',
                sz=sz, color='FFFFFF' if f > 0.55 else '000000', bold=(i == j))


def node(sl, x, y, w, h, text, sz=1400):
    """An operation (rounded box)."""
    box(sl, x, y, w, h, text if isinstance(text, list) else [text], fill='F2F2F2', line='7F7F7F', sz=sz)


def bend(t, amp):
    """Lateral offset of an S-shaped spine at relative height t in [0, 1]. Illustrative."""
    return amp * (math.sin(math.pi * t) * 0.9 + 0.55 * math.sin(2 * math.pi * t))


def spine(sl, x, y, h, amp, vertebrae=False, color='404040'):
    P = lambda t: (x + bend(t, amp), y + t * h)
    if vertebrae:
        for k in range(17):
            px, py = P((k + 0.5) / 17)
            vw = 0.2 + 0.012 * k
            box(sl, px - vw / 2, py - h / 17 * 0.36, vw, h / 17 * 0.72, [], fill='F2F2F2', line='7F7F7F', shape='rect')
    else:
        poly(sl, [P(k / 40) for k in range(41)], color=color, w=28575)


def walker(sl, x, y, h, amp, fill, ln, dash=False):
    """A frontal walking silhouette of height h; the trunk is shifted sideways by the bend. Illustrative."""
    half = [(.16, .035), (.19, .11), (.24, .125), (.33, .105), (.43, .085), (.50, .10), (.56, .105)]
    s = lambda t: bend((t - .16) / .40, amp) * h if .16 < t < .56 else 0
    right = [(x + w_ * h + s(t), y + t * h) for t, w_ in half]
    left = [(x - w_ * h + s(t), y + t * h) for t, w_ in half]
    legs_r = [(x + .09 * h, y + .78 * h), (x + .10 * h, y + h), (x + .03 * h, y + h), (x + .015 * h, y + .64 * h)]
    legs_l = [(x - .015 * h, y + .64 * h), (x - .05 * h, y + .94 * h), (x - .11 * h, y + .94 * h), (x - .095 * h, y + .75 * h)]
    pts = right + legs_r + legs_l + left[::-1] + [right[0]]
    poly(sl, pts, color=ln, w=12700, fill=None if dash else fill, dash=dash)
    if not dash:
        box(sl, x - .055 * h, y, .11 * h, .15 * h, [], fill=fill, line=ln, shape='ellipse')


def new(layout, section, title):
    sl = prs.slides.add_slide(layout)
    count[0] += 1
    set_title(sl, title)
    sldnum(sl, count[0])
    nav(sl, section)
    return sl


# --- slide 1: cover (edited in place)
TITLE = 'Can Real Spine Curves Improve Gait-Based Scoliosis Screening?'
s1 = old[0]


def set_runs(shape, texts):
    ts = shape._element.findall('.//' + A + 't')
    assert len(ts) == len(texts), (len(ts), texts)
    for t, v in zip(ts, texts):
        t.text = v


set_runs(s1.shapes[0], [TITLE])
set_runs(s1.shapes[1], ['Presenters: ', 'Yu-An Tang, Shiang-Yu Hou'])
set_runs(s1.shapes[2], ['AIMI Final Project', 'National Yang Ming Chiao Tung University', 'December 2026'])

# --- slide 2: outline (edited in place)
s2 = old[1]
OUTLINE = {
    'Introduction': (['Research question', 'Why rare classes matter'], 'Slide 3'),
    'Method': (['Two ways to synthesize gait', 'How HYB-02 warps', 'Plan and changes', 'Checking the geometry'], 'Slides 4–8'),
    'Experiments': (['Setting and data ratio', 'What failed', 'HYB-02 on two tests'], 'Slides 9–15'),
    'Conclusion': (['What we can and cannot claim'], 'Slide 16'),
    'Discussion': (['Which test to trust?', 'Limits and next steps'], 'Slides 17–18'),
}
for sh in s2.shapes:
    if sh.name == 'Outline label paper':
        set_runs(sh, ['What we did and found'])
        sh.name = 'Outline label done'
    elif sh.name == 'Outline label mine':
        set_runs(sh, ['What is still open'])
        sh.name = 'Outline label open'
    for sec, (subs, rng) in OUTLINE.items():
        if sh.name == 'Outline ' + sec:
            ps = sh._element.findall('.//' + A + 'p')
            first = ps[1]
            for p in ps[2:]:
                p.getparent().remove(p)
            tmpl = copy.deepcopy(first)
            first.find('.//' + A + 't').text = subs[0]
            for t in subs[1:]:
                q = copy.deepcopy(tmpl)
                q.find('.//' + A + 't').text = t
                first.getparent().append(q)
        elif sh.name == 'Outline slides ' + sec:
            sh._element.find('.//' + A + 't').text = rng

# --- 3 : research question
sl = new(TITLE_ONLY, 'Introduction', 'Screening Gets Worse When Patients Are Rare')
textbox(sl, 0.92, 2.0, 11.5, 0.4, ['Gait video needs no X-ray, so it suits large-scale screening. But scoliosis affects only 2–4% of adolescents.'],
        sz=1800, font='Times New Roman', inset=False)
with picture(sl, 0.92, 2.55, 11.6, 3.38, 'Left: published accuracy falls from 95.2% to 49.5%. Right: recall by class of the model trained on real data only.'):
    bars(sl, 1.75, 2.6, 3.9, 3.0, 'Published accuracy of ScoNet-MT', [['1 : 1 : 2'], ['1 : 1 : 16']], [95.2, 49.5], None, 0, 100, 25, '%',
         [LIGHT, DARK])
    dots(sl, 7.4, 2.6, 4.9, 3.0, 'Our model on real data only (1 : 1 : 8): recall by class',
         [(c.capitalize(), vals('E1', 'recall_' + c)) for c in ('negative', 'neutral', 'positive')], 0, 100, 25, hot=1)
    small(sl, 1.25, 5.62, 4.9, 'positive : neutral : negative in training', sz=1300, align='ctr', color='595959')
    small(sl, 7.4, 5.62, 4.9, f'overall accuracy {pm("E1", "accuracy")}%', sz=1300, align='ctr', color='595959')
textbox(sl, 0.92, 5.98, 11.5, 0.4, ['Can synthetic gait built from real X-ray spine curves fill in the rare classes?'], sz=2200,
        font='Times New Roman', inset=False, color=RED)
footnote(sl, 'Left: from the Scoliosis1K paper. Right: 749 test sequences; dots are 3 seeds, whiskers are SD. Neutral: borderline cases.')

# --- 4 : two ways
sl = new(TITLE_ONLY, 'Method', 'Two Ways to Turn a Spine Curve into a Gait Silhouette')
with picture(sl, 0.85, 2.0, 11.7, 3.8, 'Route A bends and renders a 3D body. Route B (HYB-02) warps silhouettes of real negative subjects.'):
    small(sl, 0.85, 2.3, 1.5, 'X-ray curve', sz=1400, align='ctr', bold=True, color='000000')
    spine(sl, 1.55, 2.95, 1.9, 0.17)
    line(sl, 2.1, 3.9, 2.75, 3.9)
    small(sl, 2.55, 2.3, 1.7, '17-vertebra spine', sz=1400, align='ctr', bold=True, color='000000')
    spine(sl, 3.3, 2.95, 1.9, 0.2, vertebrae=True)
    line(sl, 3.85, 3.7, 4.65, 3.05)
    line(sl, 3.85, 4.1, 4.65, 4.8)
    # row A
    small(sl, 4.75, 2.05, 5.0, 'A.  Fully synthetic body', sz=1600, bold=True, color=GREEN)
    node(sl, 4.75, 2.72, 1.9, 0.72, ['Bend a 3D body', '(SMPL-X)'])
    line(sl, 6.7, 3.08, 7.05, 3.08)
    node(sl, 7.1, 2.72, 1.7, 0.72, ['Add walking,', 'render'])
    line(sl, 8.85, 3.08, 9.2, 3.08)
    for k in range(3):
        walker(sl, 9.6 + k * 0.5, 2.42, 1.35, 0.05, 'E2F0D9', GREEN)
    small(sl, 11.15, 2.85, 1.0, 'Synthetic body', sz=1500, bold=True, color='000000')
    line(sl, 4.75, 3.98, 12.42, 3.98, color='D9D9D9', w=9525, arrow=False)
    # row B
    small(sl, 4.75, 4.1, 5.5, 'B.  Real gait, warped (HYB-02)', sz=1600, bold=True, color=BLUE)
    for k in range(3):
        walker(sl, 5.0 + k * 0.5, 4.5, 1.2, 0.0, 'DCE6F2', BLUE)
    small(sl, 6.25, 4.85, 0.85, 'real negatives', sz=1300, color='595959')
    line(sl, 7.1, 5.1, 7.4, 5.1)
    node(sl, 7.45, 4.74, 1.45, 0.72, ['Warp by the', 'spine shift'])
    line(sl, 8.95, 5.1, 9.2, 5.1)
    for k in range(3):
        walker(sl, 9.6 + k * 0.5, 4.5, 1.2, 0.0, 'FFFFFF', LIGHT, dash=True)
        walker(sl, 9.6 + k * 0.5, 4.5, 1.2, 0.05, 'DCE6F2', BLUE)
    small(sl, 11.15, 4.95, 1.4, 'HYB-02', sz=1500, bold=True, color=RED)
points(sl, 5.87, [('Same amount', '537 sequences: 89 negative, 224 neutral, 224 positive. B warps training-set negatives only.')], sz=1700)
footnote(sl, 'Curve, spine and silhouettes are illustrative, not data. The real curves come from the AASCE X-ray set.')

# --- HYB-02 step by step (research/hyb02_prepare.py, project_e13_gait in research/e14_hybrid_v2.py)
sl = new(TITLE_ONLY, 'Method', 'How HYB-02 Warps a Real Silhouette')
with picture(sl, 0.85, 1.95, 11.7, 2.05, 'Four steps: real negative clip, target angle, shift at each height, new label by angle.'):
    for sx, t in [(0.92, '1. Take a real negative clip'), (3.72, '2. Set the target angle'), (6.52, '3. Shift each height'), (9.32, '4. Label by the angle')]:
        small(sl, sx, 1.98, 2.75, t, sz=1500, bold=True, color='000000')
    walker(sl, 1.95, 2.42, 1.5, 0.0, 'DCE6F2', BLUE)
    line(sl, 2.85, 3.15, 3.5, 3.15)
    spine(sl, 4.6, 2.5, 1.35, 0.2, vertebrae=True)
    line(sl, 5.6, 3.15, 6.25, 3.15)
    walker(sl, 7.5, 2.42, 1.5, 0.0, 'F2F2F2', 'A6A6A6')
    for k in range(7):                                     # one arrow per height, as long as the (illustrative) shift
        tt = (k + 0.5) / 7
        off = bend(tt, 0.05) * 1.5 * 3.2
        yy = 2.42 + (.16 + .40 * tt) * 1.5
        if abs(off) > 0.05:
            line(sl, 7.5, yy, 7.5 + off, yy, color=RED, w=15875)
    line(sl, 8.4, 3.15, 9.05, 3.15)
    walker(sl, 9.75, 2.42, 1.5, 0.0, 'FFFFFF', LIGHT, dash=True)
    walker(sl, 9.75, 2.42, 1.5, 0.05, 'DCE6F2', BLUE)
    for k, (a, b) in enumerate([('0–5°', 'negative'), ('8–12°', 'neutral'), ('15–45°', 'positive')]):
        small(sl, 10.5, 2.62 + k * 0.36, 0.85, a, sz=1500, color='000000')
        small(sl, 11.35, 2.62 + k * 0.36, 1.1, b, sz=1500, bold=True, color='000000')
for k, (h_, tx) in enumerate([('Moves', 'trunk, shoulders and the outline of the ribs'), ('Stays', 'legs, top of the head and walking rhythm'),
                              ('Zero warp', 'control: same clip and same new label, but **0 px** shift'),
                              ('Sine warp', 'control: same steps, but an ideal sine curve instead of the X-ray curve')]):
    label(sl, 0.92, 4.35 + k * 0.48, 11.5, h_, tx, sz=1900)
footnote(sl, 'Drawings are illustrative, not to scale.')

# --- size of the warp: drawn person (make_warp_example.py) and the shifts measured on the 537 clips
sl = new(TITLE_ONLY, 'Method', 'The Warp Moves the Body by Only a Few Pixels')
WS = EXTRA['warp_max_shift_px']
WX = json.load(open(os.path.join(HERE, 'assets', 'drawn_person.json'), encoding='utf-8'))


def person_png(name, ref=None):
    """Blue silhouette on white, enlarged without smoothing. With ref: pixels that changed clearly are red."""
    a = Image.open(os.path.join(HERE, 'assets', f'drawn_person_{name}.png')).convert('L')
    out = Image.new('RGB', a.size, 'white')
    b = ref and Image.open(os.path.join(HERE, 'assets', f'drawn_person_{ref}.png')).convert('L')
    for q in ((qx, qy) for qx in range(a.width) for qy in range(a.height)):
        f = a.getpixel(q) / 255
        c = tuple(int(255 + (v - 255) * f) for v in (0x8F, 0xAE, 0xD6))
        out.putpixel(q, (0xB2, 0x3B, 0x2E) if b and abs(b.getpixel(q) - a.getpixel(q)) > 40 else c)
    f = io.BytesIO()
    out.crop((16, 0, 48, 64)).resize((32 * 20, 64 * 20), Image.NEAREST).save(f, 'PNG')
    f.seek(0)
    return f


small(sl, 0.92, 2.0, 5.9, 'A drawn person, warped by our code', sz=1600, align='ctr', bold=True, color='000000')
for k, (nm, ref, h1, h2) in enumerate([('before', None, 'Before', 'no shift'), ('10deg', 'before', '10°, neutral', f'{WX["10"]:.1f} px'),
                                      ('30deg', 'before', '30°, positive', f'{WX["30"]:.1f} px')]):
    px = 1.15 + k * 1.95
    pic = sl.shapes.add_picture(person_png(nm, ref), *(Emu(int(v * I)) for v in (px, 2.42, 1.5, 3.0)))
    pic._element.nvPicPr.cNvPr.set('id', str(nid()))
    pic._element.nvPicPr.cNvPr.set('descr', f'Drawn silhouette, {h1}: {h2}')
    small(sl, px - 0.2, 5.47, 1.9, h1, sz=1500, align='ctr', bold=True, color='000000')
    small(sl, px - 0.2, 5.74, 1.9, h2, sz=1400, align='ctr', color=RED if ref else '595959')
with picture(sl, 7.0, 1.95, 5.5, 4.15, 'Mean largest shift per clip: HYB-02 0.3, 1.3 and 3.6 px; sine warp 0.2, 1.0 and 2.9 px.'):
    small(sl, 7.1, 2.0, 5.3, 'Our 537 clips: largest shift per clip', sz=1600, align='ctr', bold=True, color='000000')
    Yw = axis(sl, 7.9, 2.42, 4.5, 3.05, 0, 6, 2, ' px')
    for i, lab in enumerate(['negative', 'neutral', 'positive']):
        cx = 7.9 + 4.5 * (i + 0.5) / 3
        for dx, m, c in [(-0.29, 'HYB02', DARK), (0.29, 'HYB02_SINE', LIGHT)]:
            a, e = WS[m][lab]['mean'], WS[m][lab]['sd']
            box(sl, cx + dx - 0.22, Yw(a), 0.44, Yw(0) - Yw(a), [], fill=c, line=c, shape='rect')
            errbar(sl, cx + dx, Yw(max(a - e, 0)), Yw(a + e))
            small(sl, cx + dx - 0.4, Yw(a + e) - 0.28, 0.8, f'{a:.1f}', sz=1400, align='ctr', bold=True, color='000000')
        small(sl, cx - 0.75, 5.54, 1.5, lab, sz=1400, align='ctr', bold=True, color='000000')
    for lx, c, nm in ((8.1, DARK, 'HYB-02'), (9.3, LIGHT, 'sine warp')):
        box(sl, lx, 2.9, 0.16, 0.16, [], fill=c, line=c, shape='rect')
        small(sl, lx + 0.24, 2.86, 1.2, nm, sz=1300)
label(sl, 0.92, 6.14, 11.5, 'Size', 'the image is 64 × 64 px, and the shift is already enlarged 1.65 times, a setting without clinical basis', sz=1700)
footnote(sl, 'Left: not a participant; ideal sine curve, frontal view; red pixels changed. Right: means, whiskers SD (n = 89, 224, 224).')

# --- plan against what was done (sources: the November proposal, RESEARCH_PLAN_3D.md, RESEARCH_PLAN_V3.md)
sl = new(TITLE_ONLY, 'Method', 'What We Planned and What We Changed')
table(sl, 0.92, 2.0, [1.75, 3.05, 3.4, 3.3],
      [['', 'Original plan', 'What we did', 'Why, or what it means'],
       ['Main method', 'fully synthetic bodies (route A)', 'added route B: warp real gait', 'route A failed its goal'],
       ['Spine model', 'frontal curve only', '3D spine, moving ribs and shoulders', 'a frontal curve has no rotation'],
       ['Controls', 'repeat real cases, class weights', 'added zero warp and sine warp', 'does the spine shape matter?'],
       ['How to test', 'clip length not specified', 'whole sequence and 30-frame clips', 'training used only 30 frames'],
       ['Test set', 'look once, at the end', 'scores seen several times', 'all results are **exploratory**'],
       ['Not finished', 'class ratios, stronger baseline', 'prepared, but no results', 'effect on rarer classes **unknown**']],
      sz=1500, rowh=0.5, left=(0, 1, 2, 3))
textbox(sl, 0.92, 5.8, 11.5, 0.4, ['Original goal: synthetic bodies should beat repeated real data. **They did not** (slide 12).'], sz=1900, font='Times New Roman', inset=False)
footnote(sl, 'Original plan: our course proposal, November 2026. Synthetic-only training was used only as pretraining (slide 20).')

# --- 5 : geometry
sl = new(TITLE_ONLY, 'Method', 'The Geometry Improved, but Only in Simulation')
CT = {r['loss_type']: r for r in rows('b/CT-05-ce709c8/summary.csv') if r['template_mode'] == 'cross' and r['yaw_deg'] == 'ALL'}
E13 = [r for r in rows('a/V2.3/e12_vs_e13_summary.csv') if r['group'] == 'positive'][0]
ct = [float(CT[k]['rotation_deg_mean']) for k in ('mask', 'density')]
cs = [float(CT[k]['rotation_deg_sd']) for k in ('mask', 'density')]
keep = [100 * (1 - int(E13[k + '_reduced_count']) / int(E13['n'])) for k in ('e12', 'e13')]
with picture(sl, 0.92, 2.05, 11.6, 3.5, 'Rotation error 22.9 degrees with a binary mask and 10.0 with CT density. Share of bodies with full deformation 46.9% and 74.1%.'):
    bars(sl, 1.6, 2.1, 4.4, 3.35, 'Error in recovered 3D rotation (degrees)', [['Binary mask', 'n = 180'], ['CT density', 'n = 180']], ct, cs, 0, 40, 10, '°',
         [LIGHT, DARK])
    bars(sl, 7.8, 2.1, 4.4, 3.35, 'Share of bodies that keep the full bend', [['Spine only', 'n = 224'], ['+ ribs, shoulders', 'n = 224']],
         keep, None, 0, 100, 25, '%', [LIGHT, DARK])
points(sl, 5.68, [('Left', 'matching CT density instead of a binary mask cuts the error by more than half. Only 5 spine templates.'),
                  ('Right', 'not accuracy. Moving ribs and shoulders avoids mesh damage, so **HYB-02 uses this version**.')], sz=1600, gap=300)
footnote(sl, 'Left: simulated projections, template differs from target; whiskers are SD over simulations. Neither chart shows better screening.')

# --- 6 : setting
sl = new(BODY, 'Experiments', 'Experimental Setting: Each Control Rules Out One Explanation')
set_body(sl, ['Scoliosis1K, official 1:1:8 split',
              (1, '744 training, 749 test sequences'),
              'Same network (ScoNet-MT), 20,000 steps',
              (1, '3 seeds for the main models'),
              'Main metric: Macro F1',
              'Input: silhouettes. We also tried body pose (slide 17)',
              '**Exploratory**: we have seen the test scores several times'], 0.92, 2.05, 4.5, 4.4, sz=1900, sub=1600, gap=700)
table(sl, 5.65, 2.2, [1.7, 2.65, 2.42],
      [['Model', 'Added to the real data', 'Question it answers'],
       ['Repeat real', 'more draws of rare real cases', 'baseline'],
       ['Synthetic body', 'fully synthetic bodies', 'do synthetic people help?'],
       ['Zero warp', 'real negatives, 0 px shift', 'is a spine shape needed?'],
       ['Sine warp', 'real negatives, sine curve', 'is a real curve needed?'],
       ['**HYB-02**', 'real negatives, X-ray curve', 'our main method']], sz=1500, rowh=0.5, left=(0, 1, 2), rules=(3,))
textbox(sl, 5.65, 5.45, 6.8, 0.9, ['The three warp sets use the same 537 clips and class labels. Only the shift differs.'],
        sz=1700, font='Times New Roman', inset=False)

# --- training data: what is stored and what one batch contains (SourceBalancedSampler in synthgait/extensions.py)
sl = new(TITLE_ONLY, 'Experiments', 'How Much of the Training Data Is Synthetic?')
REAL, SYN = (596, 74, 74), (89, 224, 224)
assert sum(REAL) == 744 and sum(SYN) == 537
with picture(sl, 0.92, 2.0, 6.0, 3.75, 'Stored sequences: negative 596 real and 89 synthetic; neutral and positive each 74 real and 224 synthetic.'):
    small(sl, 1.2, 2.05, 5.6, 'Stored training sequences', sz=1600, align='ctr', bold=True, color='000000')
    Yd = axis(sl, 1.75, 2.45, 5.0, 2.95, 0, 800, 200, '')
    for i, nm in enumerate(('negative', 'neutral', 'positive')):
        cx, a, b = 1.75 + 5.0 * (i + 0.5) / 3, REAL[i], SYN[i]
        box(sl, cx - 0.42, Yd(a), 0.84, Yd(0) - Yd(a), [str(a)], fill=DARK, line=DARK, shape='rect', sz=1300, color='FFFFFF', bold=True)
        box(sl, cx - 0.42, Yd(a + b), 0.84, Yd(a) - Yd(a + b), [str(b)], fill='E9B8B1', line=RED, shape='rect', sz=1300, bold=True)
        small(sl, cx - 0.85, Yd(a + b) - 0.29, 1.7, f'{100 * b / (a + b):.0f}% synthetic', sz=1400, align='ctr', bold=True, color=RED)
        small(sl, cx - 0.75, 5.46, 1.5, nm, sz=1400, align='ctr', bold=True, color='000000')
    for lx, c, ln_, nm in ((3.75, DARK, DARK, 'real'), (4.75, 'E9B8B1', RED, 'synthetic')):
        box(sl, lx, 2.62, 0.16, 0.16, [], fill=c, line=ln_, shape='rect')
        small(sl, lx + 0.24, 2.58, 1.2, nm, sz=1300)
with picture(sl, 7.3, 2.0, 5.2, 3.75, 'One training batch has 8 sequences, on average 4 negative, 2 neutral and 2 positive. One of the 8 is synthetic.'):
    small(sl, 7.4, 2.05, 5.0, 'One training batch: 8 sequences', sz=1600, align='ctr', bold=True, color='000000')
    for k, nm in enumerate(('neg', 'neg', 'neg', 'neg', 'neu', 'neu', 'pos', 'pos')):
        hot = k == 5
        bx, by = 7.75 + (k % 4) * 1.12, 2.65 + (k // 4) * 1.12
        box(sl, bx, by, 0.94, 0.94, [nm], fill='E9B8B1' if hot else DARK, line=RED if hot else DARK, shape='rect', sz=1600,
            color='000000' if hot else 'FFFFFF', bold=True)
    small(sl, 7.4, 4.98, 5.0, '1 of 8 is synthetic (12.5%), from any class', sz=1500, align='ctr', bold=True, color=RED)
    small(sl, 7.4, 5.32, 5.0, 'classes are drawn 1 : 1 : 2 on average', sz=1400, align='ctr', color='595959')
points(sl, 5.83, [('In total', f'all 744 real training sequences plus 537 synthetic ones, so **{100 * 537 / 1281:.0f}%** of the {1281:,} stored sequences are synthetic.')], sz=1700)
footnote(sl, 'Same for the synthetic bodies, zero warp, sine warp and HYB-02. The naive mix (slide 11) had 448 synthetic sequences and no such rule.')

# --- 7 : naive mixing
sl = new(TITLE_ONLY, 'Experiments', 'Naive Mixing Taught the Model to Spot Fakes')
with picture(sl, 0.92, 2.05, 8.2, 3.6, 'Test counts. Real data only: mostly on the diagonal. Naive mix: 748 of 749 sequences are predicted negative.'):
    matrix(sl, 1.6, 2.1, 1.05, 'Real data only', [c for c in cms('E1')][0])
    matrix(sl, 5.6, 2.1, 1.05, 'Naive mix: real + synthetic', cms('E4')[0])
    small(sl, 1.0, 5.32, 4.35, f'Macro F1 {vals("E1", "macro_f1")[0]:.1f}%', sz=1600, align='ctr', color='000000')
    small(sl, 5.0, 5.32, 4.35, f'Macro F1 **{vals("E4", "macro_f1")[0]:.1f}%**', sz=1600, align='ctr', color='000000', bold=True)
neg4 = sum(r[0] for r in cms('E4')[0])
textbox(sl, 9.3, 2.35, 3.2, 3.4,
        [f'On the test set, the naive mix calls **{neg4} of 749** sequences negative',
         'On its own training set, all 744 real sequences are called negative',
         'All 448 synthetic ones are called neutral or positive'], sz=1800, font='Times New Roman', gap=900, inset=False)
points(sl, 5.8, [('Why', 'only the rare classes had synthetic samples, so “looks synthetic” became a shortcut for “patient”.')], sz=1700)
footnote(sl, f'Test sequence counts, rows are true classes. One seed each. Adding synthetic negatives did not help (Macro F1 {vals("E7_neg", "macro_f1")[0]:.1f}%).')

# --- 8 : fully synthetic
sl = new(TITLE_ONLY, 'Experiments', 'Fully Synthetic Bodies Never Beat Repeating Real Data')
with picture(sl, 0.92, 2.05, 7.4, 4.2, 'Macro F1: 2D-curve body 68.4%, 3D-spine body 68.0%, calibrated body 70.9%, repeat real 82.2%.'):
    dots(sl, 1.6, 2.1, 6.6, 4.1, 'Macro F1 on the official test set',
         [(['2D-curve body', 'first version'], vals('E9', 'macro_f1')), (['3D-spine body', 'route A'], vals('E12', 'macro_f1')),
          (['Calibrated body', 'closer to real data'], vals('E14', 'macro_f1')), (['Repeat real', 'baseline'], vals('E2', 'macro_f1'))], 50, 90, 10, ref=3)
gapv = mean(vals('E12', 'macro_f1')) - mean(vals('E2', 'macro_f1'))
textbox(sl, 8.7, 2.4, 3.75, 3.8,
        [f'With 1 synthetic sequence in every batch the collapse is gone, but the 3D-spine body is still **{abs(gapv):.1f} points** below repeat real',
         'A simple classifier still tells synthetic from real with **100%** accuracy',
         'The calibrated body copies the size and motion of real data. It has one seed, so its gain is not confirmed'], sz=1800, font='Times New Roman', gap=1100, inset=False)
footnote(sl, 'n = 749 per seed. Dots: seeds (3 each; the calibrated body has 1). Whiskers: SD over seeds. The axis starts at 50%.')

# --- 9 : source gap
sl = new(TITLE_ONLY, 'Experiments', 'Keeping Real Gait Makes the Source Harder to Spot')
PR = {r['method']: (100 * float(r['source_bacc']), 100 * float(r['angle_bacc'])) for r in rows('a/SRC-02/probes.csv') if r['feature'] == 'frozen E1'}
h2 = json.load(open(os.path.join(REP, 'a/V2.3/hyb02_summary.json')))
e14 = json.load(open(os.path.join(REP, 'a/V2.3/e14_frozen_summary.json')))
PR['HYB-02'] = (100 * h2['e16_frozen_e1']['balanced_accuracy'], 100 * h2['signal_frozen_e1']['balanced_accuracy'])
PR['E14'] = (100.0, 100 * e14['angle_frozen_e1']['balanced_accuracy'])
with picture(sl, 0.92, 1.97, 7.6, 4.55, 'Scatter plot: synthetic bodies are spotted 100% of the time; HYB-02 76.0% of the time with 52.4% for the curve classes.'):
    X0, Y0, W, H = 1.65, 2.3, 6.6, 3.6
    Y = axis(sl, X0, Y0, W, H, 20, 60, 10)
    X = lambda v: X0 + (v - 45) / 60 * W
    for v in range(50, 101, 10):
        small(sl, X(v) - 0.4, Y0 + H + 0.06, 0.8, f'{v}%', sz=1300, align='ctr', color='595959')
    line(sl, X(50), Y0, X(50), Y0 + H, color='7F7F7F', w=9525, arrow=False, dash=True)
    line(sl, X0, Y(33.3), X0 + W, Y(33.3), color='7F7F7F', w=9525, arrow=False, dash=True)
    small(sl, X0 + 0.65, Y(33.3) - 0.27, 1.2, 'chance', sz=1300, color='7F7F7F', italic=True)
    small(sl, X0, Y0 + H + 0.32, W, 'How often a classifier spots the synthetic clip (lower is better)', sz=1400, align='ctr', color='000000')
    small(sl, X0 - 0.6, 2.02, 6.0, 'How well the three curve classes can be told apart (higher is better)', sz=1400, color='000000')
    for k, nm, fc, lc, dx, dy, al in (('E9', '2D-curve body', 'E2F0D9', GREEN, -1.6, -0.14, 'r'), ('E12', '3D bodies (2 versions)', 'E2F0D9', GREEN, -2.0, 0.09, 'r'), ('E14', '', 'E2F0D9', GREEN, 0, 0, 'r'),
                                  ('zero', 'real gait, little or no warp', 'DCE6F2', BLUE, 0.13, 0.0, 'l'), ('warp', '', 'DCE6F2', BLUE, -0.95, -0.12, 'r'),
                                  ('hybrid', '', 'DCE6F2', BLUE, 0.13, -0.16, 'l'), ('HYB-02', '', 'F8E3E0', RED, 0, 0, 'l')):
        px, py = X(PR[k][0]), Y(PR[k][1])
        dot(sl, px, py, 0.2 if k == 'HYB-02' else 0.16, fill=fc, ln=lc)
        if nm:
            small(sl, px + dx, py + dy, -dx - 0.13 if al == 'r' else 2.6, nm, sz=1400, align=al, color='000000')
    small(sl, X(PR['HYB-02'][0]) + 0.18, Y(PR['HYB-02'][1]) - 0.14, 2.6, f'HYB-02  ({PR["HYB-02"][0]:.1f}%, {PR["HYB-02"][1]:.1f}%)', sz=1500, color=RED, bold=True)
textbox(sl, 8.8, 2.4, 3.65, 3.9,
        ['**How we measure**: a fixed network, trained on real data only, turns each clip into numbers. A simple classifier learns from some clips and is scored on the others',
         f'**Real or synthetic?** Guessing gives 50%. HYB-02 gets {PR["HYB-02"][0]:.1f}%, unwarped clips {PR["zero"][0]:.1f}%',
         f'**Which curve class?** Guessing gives 33.3%. The 3D-spine body gets {PR["E12"][1]:.1f}%, HYB-02 {PR["HYB-02"][1]:.1f}%'],
        sz=1800, font='Times New Roman', gap=1100, inset=False)
footnote(sl, 'Percentages are balanced accuracy from cross-validation on training data. Real or synthetic: 300–318 clips; curve class: 267 or 537.')

# --- 10 : whole sequence
MODELS = [(['Repeat real', 'baseline'], 'E2'), (['Zero warp', '0 px'], 'HYB02_ZERO'), (['Sine warp', 'ideal curve'], 'HYB02_SINE'), (['HYB-02', 'X-ray curve'], 'HYB02')]
sl = new(TITLE_ONLY, 'Experiments', 'Whole-Sequence Test: HYB-02 Wins in All Three Seeds')
with picture(sl, 0.92, 2.0, 11.6, 3.7, 'Macro F1 and neutral recall for repeat real, zero warp, sine warp and HYB-02. HYB-02 is highest in both.'):
    dots(sl, 1.6, 2.05, 4.75, 3.6, 'Macro F1', [(n, vals(m, 'macro_f1')) for n, m in MODELS], 50, 100, 10, ref=0, hot=3)
    dots(sl, 7.55, 2.05, 4.75, 3.6, 'Neutral recall', [(n, vals(m, 'recall_neutral')) for n, m in MODELS], 50, 100, 10, ref=0, hot=3)
c = CON['HYB - E2', 'all']
nr = vals('HYB02', 'recall_neutral')
points(sl, 5.78, [('Macro F1', f'{pm("HYB02", "macro_f1")}% against {pm("E2", "macro_f1")}%: **{sg(c["mean_pp"])} points** (95% CI {sg(c["ci95_lo"])} to {sg(c["ci95_hi"])}).'),
                  ('Neutral recall', f'the gain is large but unstable: from {min(nr):.1f}% to {max(nr):.1f}% across seeds.')], sz=1700, gap=300)
footnote(sl, 'Each 300-frame sequence is pooled once. n = 749 per seed; dots are 3 seeds, whiskers are SD. The axis starts at 50%.')

# --- 11 : the key slide
sl = new(TITLE_ONLY, 'Experiments', '30-Frame Test: the Advantage Is No Longer Clear')
with picture(sl, 0.85, 2.0, 11.75, 3.68, 'Paired differences with 95% intervals. HYB-02 minus repeat real: +5.95 on whole sequences, +1.91 on 30-frame clips. Minus zero warp: +3.23 and -1.03.'):
    small(sl, 0.92, 2.05, 3.7, 'Same weights, two ways to test', sz=1600, bold=True, color='000000')
    small(sl, 0.92, 2.5, 3.7, 'Whole sequence', sz=1500, color=DARK, bold=True)
    box(sl, 0.92, 2.8, 3.0, 0.26, [], fill='D9D9D9', line=DARK, shape='rect')
    small(sl, 0.92, 3.12, 3.7, 'max over 300 frames → one score', sz=1400)
    small(sl, 0.92, 3.75, 3.7, '30-frame clips', sz=1500, color=RED, bold=True)
    for k in range(10):
        box(sl, 0.92 + k * 0.3, 4.05, 0.24, 0.26, [], fill='F8E3E0', line=RED, shape='rect')
    small(sl, 0.92, 4.37, 3.7, 'max inside each of 10 clips → mean score', sz=1400)
    textbox(sl, 0.92, 4.85, 3.6, 0.8, ['**Why test twice?** The model only ever trained on 30 frames. A real gain should not depend on the number of test frames'], sz=1400,
            font='Times New Roman', inset=False, color='222222')
    line(sl, 4.75, 2.1, 4.75, 5.6, color='D9D9D9', w=9525, arrow=False)
    small(sl, 5.0, 2.05, 7.4, 'Paired difference in Macro F1 (percentage points)', sz=1600, bold=True, color='000000')
    FX, FW, FY, FH = 6.95, 3.45, 2.5, 2.75
    XV = lambda v: FX + (v + 8) / 20 * FW
    for v in (-8, -4, 0, 4, 8, 12):
        line(sl, XV(v), FY, XV(v), FY + FH, color='404040' if v == 0 else 'E3E3E3', w=15875 if v == 0 else 9525, arrow=False)
        small(sl, XV(v) - 0.3, FY + FH + 0.05, 0.6, sg(v, 0) if v else '0', sz=1300, align='ctr', color='595959')
    for i, (nm, k) in enumerate((('HYB-02 − repeat real', 'HYB - E2'), ('HYB-02 − zero warp', 'HYB - ZERO'), ('HYB-02 − sine warp', 'HYB - SINE'))):
        k = k.replace('HYB - ZERO', 'HYB - ZERO')
        yc = FY + 0.46 + i * 0.92
        small(sl, 4.95, yc - 0.13, 1.8, nm, sz=1400, color='000000', bold=True)
        for off, pool, col in ((-0.19, 'all', DARK), (0.19, 'clip30', RED)):
            r = CON[k, pool]
            m, lo, hi = (float(r[q]) for q in ('mean_pp', 'ci95_lo', 'ci95_hi'))
            line(sl, XV(lo), yc + off, XV(hi), yc + off, color=col, w=25400, arrow=False)
            for q in ('seed0_pp', 'seed1_pp', 'seed2_pp'):
                dot(sl, XV(float(r[q])), yc + off, 0.1, ln=col)
            dot(sl, XV(m), yc + off, 0.16, fill=col, ln=col)
            small(sl, FX + FW + 0.12, yc + off - 0.12, 2.0, f'{sg(m)}  ({sg(lo)}, {sg(hi)})', sz=1300, color=col, bold=True)
points(sl, 5.72, [('Against repeat real', f'the mean drops from {sg(CON["HYB - E2", "all"]["mean_pp"])} to **{sg(CON["HYB - E2", "clip30"]["mean_pp"])}**, and the interval now includes zero.'),
                  ('Against zero warp', '**no seed is better** with 30-frame clips, so we cannot credit the spine shape.')], sz=1700, gap=300)
footnote(sl, 'Large dot: mean. Small dots: 3 seeds. Bars: 95% paired t interval over seeds (df = 2), not corrected for multiple tests. n = 749.')

# --- 12 : conclusion
sl = new(BODY, 'Conclusion', 'Conclusion: Promising, but Not Yet Proven')
set_body(sl, ['Our original plan, fully synthetic bodies, did not help',
              (1, 'Synthetic was always recognizable; all three versions stayed below repeating real data'),
              'Warping real gait is promising',
              (1, f'{sg(CON["HYB - E2", "all"]["mean_pp"])} points over the baseline, in all three seeds, when the whole sequence is tested at once'),
              '**The cause is still unknown**',
              (1, 'With 30-frame clips the advantage is unclear, so we cannot credit the spine deformation'),
              (1, 'No sufficient evidence that real X-ray curves beat simple sine curves')], sz=2200, sub=1800, gap=1300)

# --- 13 : which test
sl = new(TITLE_ONLY, 'Discussion', 'Which Test Should We Trust?')
question(sl, 'Changing the test moves models in different directions. Why?')
PF = rows('a/REP-02/pooling_f1.csv')
PP = rows('a/REP-02/pose_pooling_f1.csv')
DV = rows('a/EVAL-01/summary.csv')
grp = lambda R, m, p: mean([float(r['macro_f1_pct']) for r in R if r['model'] == m and r['pooling'] == p])
SIL = [(m, grp(PF, m, 'all'), grp(PF, m, 'clip30')) for m in ('E2', 'HYB02_ZERO', 'HYB02_SINE', 'HYB02')]
POSE = [(m, grp(PP, m, 'all'), grp(PP, m, 'clip30')) for m in ('P0', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6')]
DEVP = [(m, *(100 * float([r for r in DV if r['model'] == m and r['pooling'] == p][0]['macro_f1']) for p in ('all', 'clip30')))
        for m in ('DEV_P0', 'DEV_P1', 'DEV_P2', 'DEV_P3', 'DEV_P4')]
DEVE = [('DEV_E2', *(100 * EXTRA[k]['macro_f1'] for k in ('DEV_E2_seed0_all', 'DEV_E2_seed0_clip30')))]
with picture(sl, 0.92, 2.42, 11.6, 2.68, 'On the official test set silhouette models fall and pose models rise with 30-frame clips; on validation data both rise.'):
    for x, title, sil, pose in ((1.6, 'Official test set (n = 749)', SIL, POSE), (7.55, 'Internal validation set (n = 149, 1 seed)', DEVE, DEVP)):
        small(sl, x - 0.65, 2.45, 5.6, title, sz=1500, bold=True, color='000000')
        Y = axis(sl, x, 2.85, 3.3, 1.9, 30, 90, 20)
        xa, xb = x + 0.55, x + 2.75
        for ser, col in ((pose, RED), (sil, DARK)):
            for _, a, b in ser:
                line(sl, xa, Y(a), xb, Y(b), color=col, w=19050, arrow=False)
                dot(sl, xa, Y(a), 0.1, fill=col, ln=col)
                dot(sl, xb, Y(b), 0.1, ln=col)
        small(sl, xa - 0.8, 4.8, 1.6, 'whole sequence', sz=1300, align='ctr')
        small(sl, xb - 0.8, 4.8, 1.6, '30-frame clips', sz=1300, align='ctr')
        small(sl, xb + 0.65, Y(mean([b for _, a, b in sil])) - 0.24, 1.75, 'silhouette', sz=1400, color=DARK, bold=True)
        small(sl, xb + 0.65, Y(mean([b for _, a, b in pose])) - 0.0, 1.75, 'pose' + (' or fused' if x < 5 else ''), sz=1400, color=RED, bold=True)
points(sl, 5.17, [
    ('Observation', 'we also trained models on body pose (joint positions). They rise, silhouettes drop; on validation data **both rise**'),
    ('Limitation', 'we had already seen the official scores, so picking the better-looking test now would be unfair'),
    ('Next', 'finish HYB-02 on validation data and judge it by the rule we wrote down before training')], sz=1600, gap=300)
footnote(sl, 'Provisional. Lines: Macro F1 averaged over available seeds (silhouette 3, pose 1–3). Only 15 neutral and 15 positive validation cases.')

# --- 14 : limits
sl = new(TITLE_ONLY, 'Discussion', 'What These Results Cannot Show, and What Comes Next')
table(sl, 0.92, 2.15, [3.0, 4.6, 3.9],
      [['Limit', 'Why it matters', 'Next step'],
       ['Test set seen many times', 'all comparisons are exploratory', 'confirm on new, unseen data'],
       ['Sequence-level split', 'the same person may be in training and test', 'split by subject'],
       ['Three seeds', 'intervals are wide, above all with 30-frame clips', 'run more seeds; finish the missing pose runs'],
       ['Class ratios not tested', 'we do not know the effect with even fewer patients', 'run the planned comparison up to 1:1:16'],
       ['No paired X-ray and gait', 'we cannot check that a warped gait looks like a real patient', 'collect standing X-ray and gait together'],
       ['Different label definitions', 'synthetic labels use the Cobb angle; the screening labels do not match it exactly', 'compare both on the same people']],
      sz=1500, rowh=0.54, left=(0, 1, 2))
textbox(sl, 0.92, 6.12, 11.5, 0.4, ['First step: **settle how to test**, then compare synthetic data again.'], sz=1900, font='Times New Roman', inset=False)

# --- 15 : AI use (closes the main talk; no section is highlighted in the navigation bar)
sl = new(TITLE_ONLY, None, 'How AI Was Used in This Project')
label(sl, 0.92, 2.05, 11.5, 'Tools', 'Claude Code (Anthropic), Codex (OpenAI) and Antigravity with Gemini (Google)', sz=1800)
table(sl, 0.92, 2.55, [2.6, 8.9],
      [['Step', 'What AI did'],
       ['Code', 'Wrote and revised code for synthesis, training and evaluation'],
       ['Experiments', 'Ran jobs, checked outputs and suggested follow-up controls'],
       ['Analysis and report', 'Computed the statistics and drafted the report'],
       ['Slides and charts', 'Wrote the Python script that draws our result charts from the raw result files'],
       ['Speaker script', 'Drafted the Chinese script and the read-aloud version']], sz=1700, rowh=0.4, left=(0, 1))
points(sl, 5.3, [
    ('Our part', 'set the research question and direction, obtained the datasets, and managed the machines'),
    ('Not AI-generated', 'no image generator was used; the synthetic gait comes from our own geometric pipeline')])

# --- 16 : appendix, all configurations
sl = new(TITLE_ONLY, 'Appendix', 'Appendix: All 14 Configurations')
ALL = [('E4', 'Naive mix', 'real + synthetic body'), ('E7_neg', 'Naive mix + neg.', 'also synthetic negatives'), ('E1', 'Real data only', 'ratio 1:1:8'),
       ('E12', '3D-spine body', 'synthetic body, 3D spine'), ('E9', '2D-curve body', 'synthetic body, 2D curve'), ('E14', 'Calibrated body', 'size and motion tuned'),
       ('E18', 'Feature mix, max', 'mixes real sequences'), ('E19', 'Feature mix, lerp', 'mixes real sequences'), ('E3', 'Class weights', 'real, weighted loss'),
       ('E15', 'Pretraining', 'synthetic, then real'), ('E2', 'Repeat real', 'baseline, ratio 1:1:2'), ('HYB02_ZERO', 'Zero warp', 'real gait, 0 px'),
       ('HYB02_SINE', 'Sine warp', 'real gait, sine curve'), ('HYB02', 'HYB-02', 'real gait, X-ray curve')]
tb = [['Name in this talk', 'Training data', 'Code', 'Seeds', 'Accuracy', 'Macro F1', 'Neg. recall', 'Neu. recall', 'Pos. recall']]
for m, nm, d in ALL:
    cols = ['accuracy', 'macro_f1', 'recall_negative', 'recall_neutral', 'recall_positive']
    assert vals(m, 'macro_f1'), m
    tb.append([nm, d, {'E7_neg': 'E7', 'HYB02_ZERO': '–', 'HYB02_SINE': '–', 'HYB02': '–'}.get(m, m), str(len(vals(m, 'macro_f1')))] + [pm(m, k) for k in cols])
table(sl, 0.92, 1.98, [1.8, 2.3, 0.6, 0.6, 1.24, 1.24, 1.24, 1.24, 1.24], tb, sz=1300, rowh=0.295, left=(0, 1), bold_rows=(11, 14), rules=(3, 11))
footnote(sl, 'Percent, mean ± SD over seeds, whole-sequence test, n = 749. Single-seed rows have no SD. Codes are used in the report.')

# --- 17 : appendix, paired differences
sl = new(TITLE_ONLY, 'Appendix', 'Appendix: Paired Differences Under Both Tests')
tb = [['', 'Whole sequence', '', '30-frame clips', ''], ['Macro F1 difference', 'Seed 0 / 1 / 2', 'Mean (95% CI)', 'Seed 0 / 1 / 2', 'Mean (95% CI)']]
for nm, k in (('HYB-02 − repeat real', 'HYB - E2'), ('HYB-02 − zero warp', 'HYB - ZERO'), ('HYB-02 − sine warp', 'HYB - SINE'),
              ('Zero warp − repeat real', 'ZERO - E2'), ('Sine warp − zero warp', 'SINE - ZERO')):
    r_ = [nm]
    for pool in ('all', 'clip30'):
        r = CON[k, pool]
        r_ += [' / '.join(sg(r[f'seed{s}_pp']) for s in range(3)), f'{sg(r["mean_pp"])}  ({sg(r["ci95_lo"])}, {sg(r["ci95_hi"])})']
    tb.append(r_)
table(sl, 0.92, 2.15, [2.4, 2.2, 2.35, 2.2, 2.35], tb, sz=1500, rowh=0.42, header_rows=2, spans={(0, 1): 2, (0, 3): 2})
textbox(sl, 0.92, 5.3, 11.5, 1.1, ['Zero warp already beats repeat real on the whole-sequence test, so part of the gain does not need any spine shape',
                                  'Sine warp minus zero warp changes sign between the two tests'], sz=1800, gap=400, inset=False)
footnote(sl, 'Percentage points. Paired t intervals over 3 seeds (df = 2), not corrected for multiple tests.')

# --- 18 : appendix, pose models
sl = new(TITLE_ONLY, 'Appendix', 'Appendix: Pose Models Do Not Beat Silhouettes Yet')
tb = [['Model', 'Input and training data', 'Seeds', 'Whole sequence', '30-frame clips']]
for m, d in (('P0', 'real pose'), ('P1', 'real pose, balanced sampling'), ('P2', 'pose, zero warp'), ('P3', 'pose, sine warp'),
             ('P4', 'pose, X-ray curve warp'), ('P5', 'real silhouette + pose'), ('P6', 'HYB-02 silhouette + pose'), ('E2', 'repeat real, silhouette (baseline)')):
    R = PF if m == 'E2' else PP
    g = lambda p: [float(r['macro_f1_pct']) for r in R if r['model'] == m and r['pooling'] == p]
    tb.append([m if m != 'E2' else '–', d, ', '.join(sorted({r['seed'] for r in R if r['model'] == m}))] + [f'{mean(g(p)):.1f}' for p in ('all', 'clip30')])
table(sl, 0.92, 2.1, [1.1, 4.4, 1.6, 2.2, 2.2], tb, sz=1500, rowh=0.36, left=(0, 1), bold_rows=(8,), rules=(8,))
ups = [float(b['macro_f1_pct']) - float(a['macro_f1_pct']) for a in PP if a['pooling'] == 'all' for b in PP
       if b['pooling'] == 'clip30' and (a['model'], a['seed']) == (b['model'], b['seed'])]
assert min(ups) > 0
textbox(sl, 0.92, 5.5, 11.5, 0.9, [f'All {len(ups)} pose and fused weights gain {min(ups):.0f} to {max(ups):.0f} points with 30-frame clips, but every mean stays below repeat real',
                                  '**Provisional**: seed 0 is missing for P0, P1, P4 and P6; P2 and P3 have one seed'], sz=1700, gap=300, inset=False)
footnote(sl, 'Mean Macro F1 (%) over the listed seeds, official test set, n = 749.')

# --- 19 : appendix, curves
sl = new(TITLE_ONLY, 'Appendix', 'Appendix: Real Curves Vary More Than Sine Curves')
CV = {r['family']: r for r in rows('a/V2.3/e17_summary.csv') if r['group'] == 'ALL'}
F3 = [(['X-ray', 'n = 537'], 'real_aasce'), (['Random', 'n = 537'], 'matched_random'), (['Sine', 'n = 537'], 'matched_sine')]
with picture(sl, 0.92, 2.05, 11.6, 3.45, 'Spread of the peak position and of the upper-spine share for X-ray, random and sine curves.'):
    for bx, title, col in ((1.6, 'Spread of the peak position (SD)', 'apex_t_sd'), (7.8, 'Spread of the upper-spine share (SD)', 'upper_share_sd')):
        bars(sl, bx, 2.1, 4.5, 3.3, title, [f[0] for f in F3], [float(CV[f[1]][col]) for f in F3], None, 0, 0.3, 0.1, '', [DARK, LIGHT, LIGHT], fmt='{:.3f}')
textbox(sl, 0.92, 5.6, 11.5, 0.9, ['Sine curves put the peak in almost the same place every time; random curves spread it even more than real ones',
                                  'This is a difference in **shape only**: better screening with real curves is not confirmed'], sz=1700, gap=300, inset=False)
footnote(sl, 'All three sets share the same Cobb angles. Bars are SD over curves; positions are fractions of spine length.')

# --- 20 : appendix, errors
sl = new(TITLE_ONLY, 'Appendix', 'Appendix: HYB-02 Mainly Removes Missed Neutral Cases')
with picture(sl, 0.92, 2.05, 11.6, 3.3, 'Row percentages of the confusion matrices for repeat real, zero warp and HYB-02.'):
    for i, (nm, m) in enumerate((('Repeat real', 'E2'), ('Zero warp', 'HYB02_ZERO'), ('HYB-02', 'HYB02'))):
        ms = cms(m)
        matrix(sl, 1.6 + i * 3.9, 2.1, 1.0, nm, [[sum(q[a][b] for q in ms) for b in range(3)] for a in range(3)], counts=False)
miss = lambda m: mean([100 * q[1][0] / sum(q[1]) for q in cms(m)])
textbox(sl, 0.92, 5.45, 11.5, 1.0, [f'Neutral cases called negative: {miss("E2"):.1f}% → {miss("HYB02_ZERO"):.1f}% → **{miss("HYB02"):.1f}%**',
                                   'Whole-sequence test only. With 30-frame clips this advantage is not confirmed'], sz=1800, gap=300, inset=False)
footnote(sl, 'Row percentages over 3 seeds, n = 749 per seed. Rows are true classes.')

# ---------------------------------------------------------------- drop the base deck's other slides
ids = prs.slides._sldIdLst
for sid in list(ids)[2:len(old)]:
    prs.part.drop_rel(sid.rId)
    ids.remove(sid)
prs.part.rename_slide_parts([s.rId for s in ids])
for i, sl in enumerate(prs.slides, 1):
    sl.notes_slide.notes_text_frame.text = NOTES.get(i, '')
cp = prs.core_properties
cp.title, cp.author, cp.last_modified_by = TITLE, 'Yu-An Tang, Shiang-Yu Hou', 'Yu-An Tang'
now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
cp.created = cp.modified = now
cp.revision = 1
# the base file's extended properties still list the titles of older decks: replace them
for part in prs.part.package.iter_parts():
    if str(part.partname) == '/docProps/app.xml':
        part._blob = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                      '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
                      f'<Application>Microsoft Office PowerPoint</Application><Slides>{len(prs.slides)}</Slides>'
                      f'<Notes>{len(prs.slides)}</Notes></Properties>').encode()
if not os.environ.get('SLIDE_SHAPES'):
    render_pictures()
prs.save(OUT)
print('saved', OUT, len(prs.slides), 'slides; notes missing for', [i for i in range(1, count[0] + 1) if not NOTES.get(i)])
