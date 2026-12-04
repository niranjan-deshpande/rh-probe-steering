"""Convert the HTML deck to an editable PPTX: native text boxes + a background image of everything else.
usage: python3 to_pptx.py DECKDIR WORKDIR OUT.pptx"""
import json, re, subprocess, sys, pathlib, html as htmlmod
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

deck, work, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
meta = json.loads((deck / "project/deck.json").read_text())
order = meta["order"]
links = "".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in meta["faces"].values() if "href" in f)
css = (deck / "project/deck.css").read_text()
BASE = """* { margin: 0 } body { font: 32px/1.2 sans-serif; margin:0 }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative; isolation: isolate }
aside { display: none !important } h1 { font-size: 96px; font-weight: 600 } h2 { font-size: 64px; font-weight: 600 } h3 { font-size: 44px; font-weight: 600 }
p, li, h1, h2, h3, td, th { overflow-wrap: break-word; text-wrap: pretty }
*, *::before, *::after { animation: none !important; transition: none !important }
.fragment { opacity: 1 !important; visibility: visible !important }"""
SEL = ("h1, h2, .cover-lede, .who, .event, ul.bul > li, ul.bul-s > li, .callout .txt, .callout-h .txt, "
       ".frame p, .foot-l, .limits, .repo, .cl-h, .tp-h, .soft, th, td")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
JS = r"""
<script>
function runs(el){
  const out=[];
  function walk(n){
    if(n.nodeType===3){ if(n.textContent.length){ const s=getComputedStyle(n.parentElement);
      out.push({t:n.textContent.replace(/\s+/g,' '), size:parseFloat(s.fontSize), color:s.color, w:parseInt(s.fontWeight),
                i:s.fontStyle==='italic', fam:s.fontFamily.split(',')[0].replace(/["']/g,'').trim()}); } }
    else if(n.nodeName==='BR'){ out.push({t:'\n'}); }
    else if(n.nodeType===1){ n.childNodes.forEach(walk); }
  }
  walk(el); return out;
}
async function go(){
  await document.fonts.ready;
  const res=[];
  document.querySelectorAll(%SEL%).forEach(el=>{
    if(el.closest('.fig, .lc, .dp, .bars, .legend, .epanel')) return;
    const r=el.getBoundingClientRect(); if(r.width<2) return;
    const s=getComputedStyle(el);
    res.push({x:r.left,y:r.top,w:r.width,h:r.height, li:el.tagName==='LI', align:s.textAlign,
      lh:parseFloat(s.lineHeight)/parseFloat(s.fontSize)||1.2, runs:runs(el), cls:el.className});
  });
  const pre=document.createElement('pre'); pre.id='OUT'; pre.textContent=JSON.stringify(res); document.body.appendChild(pre);
}
go();
</script>"""

def page(sid, extra="", script=""):
    h = (deck / f"project/slides/{sid}.html").read_text()
    n = order.index(sid)
    return (f"<!doctype html><html><head><meta charset='utf-8'>{links}<style>{BASE}</style><style>{css}</style>"
            f"<style>body{{counter-reset: page {n}}} {extra}</style></head><body>{h}{script}</body></html>")

def chrome(*a):
    return subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={work/'prof'}",
                           "--virtual-time-budget=8000", "--window-size=1920,1080", *a], check=True, capture_output=True, text=True).stdout

def rgb(c):
    m = re.findall(r"[\d.]+", c); return RGBColor(int(float(m[0])), int(float(m[1])), int(float(m[2])))

EMU = 12192000 / 1920  # emu per css px (13.333in wide)
prs = Presentation(); prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
blank = prs.slide_layouts[6]

for sid in order:
    src = (deck / f"project/slides/{sid}.html").read_text()
    notes = htmlmod.unescape(re.sub(r"<[^>]+>", "", re.search(r"<aside>(.*?)</aside>", src, re.S).group(1))).strip()
    f = work / f"{sid}-m.html"; f.write_text(page(sid, script=JS.replace("%SEL%", json.dumps(SEL))))
    dom = chrome("--dump-dom", f.as_uri())
    blocks = json.loads(htmlmod.unescape(re.search(r'<pre id="OUT">(.*?)</pre>', dom, re.S).group(1)))
    g = work / f"{sid}-bg.html"; g.write_text(page(sid, extra=SEL + "{visibility:hidden !important}"))
    png = work / f"{sid}-bg.png"
    chrome("--force-device-scale-factor=2", f"--screenshot={png}", g.as_uri())

    s = prs.slides.add_slide(blank)
    s.shapes.add_picture(str(png), 0, 0, prs.slide_width, prs.slide_height)
    for b in blocks:  # keep a box from running into a neighbour on its right
        for o in blocks:
            if o is not b and o["x"] > b["x"] + 40 and o["y"] < b["y"] + b["h"] and b["y"] < o["y"] + o["h"]:
                b["w"] = min(b["w"], (o["x"] - b["x"] - 24) / 1.03)
    for b in blocks:
        mx = max([r["size"] for r in b["runs"] if "size" in r] or [32])
        single = b["h"] < mx * b["lh"] * 1.5 or "repo" in b["cls"]
        pad = 1.0 if single else 1.03
        x = b["x"] - (b["w"] * (pad - 1) if b["align"] in ("right", "end") else 0)
        tb = s.shapes.add_textbox(Emu(int(x * EMU)), Emu(int(b["y"] * EMU)), Emu(int(b["w"] * pad * EMU)), Emu(int(b["h"] * EMU)))
        tf = tb.text_frame; tf.word_wrap = not single
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.TOP
        p = tf.paragraphs[0]
        p.line_spacing = round(b["lh"] * 0.84, 2)  # css line-height -> pptx multiple (font ascent+descent ~1.19em)
        p.alignment = {"center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT, "end": PP_ALIGN.RIGHT}.get(b["align"], PP_ALIGN.LEFT)
        if b["li"]:
            pPr = p._p.get_or_add_pPr(); ind = int(34 * EMU)
            pPr.set("marL", str(ind)); pPr.set("indent", str(-ind))
            bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
            tb.left = Emu(int((x - 34) * EMU)); tb.width = Emu(int((b["w"] * pad + 34) * EMU))
        rs = b["runs"]
        # trim leading/trailing whitespace across runs
        while rs and not rs[0].get("t", "").strip(): rs = rs[1:]
        if rs and "size" in rs[0]: rs[0]["t"] = rs[0]["t"].lstrip()
        if rs and "size" in rs[-1]: rs[-1]["t"] = rs[-1]["t"].rstrip()
        for r in rs:
            if r["t"] == "\n":
                p.add_line_break(); continue
            run = p.add_run(); run.text = r["t"]
            ft = run.font; ft.size = Pt(r["size"] * 0.5); ft.bold = r["w"] >= 600; ft.italic = r["i"]
            ft.color.rgb = rgb(r["color"]); ft.name = r["fam"]
    s.notes_slide.notes_text_frame.text = notes
    print(sid, len(blocks))

prs.save(out)
print(out)
