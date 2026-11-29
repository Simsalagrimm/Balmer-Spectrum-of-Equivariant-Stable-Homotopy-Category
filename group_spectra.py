
"""
One HTML file for a finite group G (needs subgroup_lattice.py, equivariant_spectrum.py,
equivariant_spectrum_local.py in the same folder):

  1. subgroup lattice (conjugacy classes, normal subgroups, names, generators, presentations,
     click two subgroups: are their O^p(H) conjugate?)
  2. Spec A(G) of the Burnside ring (Dress)
  3. lattice + Spec A(G) in one view
  4. p-local Balmer spectrum of SH(G)^c for a prime p chosen on top of the page
     (towers P(H,p,n) per conjugacy class, inclusions, topology to be added later)

Input as in subgroup_lattice.py:  a name (S4, D4, Z2xZ4, Q8, ...), --pres "a,b | a^4, b^2, (ab)^2",
or --gens "(0 1 2),(0 1)".

Usage:  python group_spectra.py S4
        python group_spectra.py --pres "a,b | a^4, b^2, (ab)^2" --prime 2 --out D4_all.html
"""
import argparse
import html as htmllib
import json
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subgroup_lattice as SL
import equivariant_spectrum as ES
import equivariant_spectrum_local as ESL
import burnside_spectrum as BS

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
 html,body{height:100%} body{font-family:Segoe UI,Arial,sans-serif;margin:0;color:#222;display:flex;flex-direction:column}
 #top{padding:8px 14px 0;background:#f3f5f8;border-bottom:1px solid #d5dbe3}
 h1{font-size:18px;margin:0 0 6px} h1 small{font-weight:400;color:#555;font-size:13px}
 #tabs{display:flex;gap:4px;flex-wrap:wrap;align-items:flex-end}
 .tab{border:1px solid #cfd6df;border-bottom:none;border-radius:6px 6px 0 0;background:#e8ecf1;padding:6px 14px;cursor:pointer;font-size:14px}
 .tab.on{background:#fff;font-weight:600} #pbar{margin-left:auto;padding:0 0 4px;font-size:14px}
 #pbar button{font-size:13px;padding:2px 8px} #pbar button.div{font-weight:700;border:2px solid #333} #pbar button.on{background:#1565c0;color:#fff;border-color:#1565c0}
 #frames{flex:1;position:relative} iframe{position:absolute;inset:0;width:100%;height:100%;border:0;display:none;background:#fff} iframe.on{display:block}
</style></head><body>
<div id="top"><h1>__LABEL__ <small>|G| = __ORDER__, __NCLS__ conjugacy classes of subgroups, __NNORM__ normal</small></h1>
 <div id="tabs"></div></div>
<div id="frames"></div>
<script>
const VIEWS = __VIEWS__;            // [{id, title, html}]
const PL = __PLIST__, P0 = __P0__;
const tabs = document.getElementById("tabs"), frames = document.getElementById("frames");
const els = {}, tabEls = {}; let pending = null;
function show(id){ if(!els[id]){ const f = document.createElement("iframe"); f.id = "f_" + id; frames.appendChild(f); els[id] = f;
    const v = VIEWS.find(v => v.id === id); f.addEventListener("load", () => { if(id === "local" && pending){ f.contentWindow.postMessage({p:pending}, "*"); pending = null; } });
    f.srcdoc = v.html; }
  for(const k in els) els[k].classList.toggle("on", k === id); for(const k in tabEls) tabEls[k].classList.toggle("on", k === id); }
VIEWS.forEach(v => { const t = document.createElement("div"); t.className = "tab"; t.textContent = v.title; t.addEventListener("click", () => show(v.id)); tabs.appendChild(t); tabEls[v.id] = t; });
// prime chooser (drives the p-local view)
const pb = document.createElement("div"); pb.id = "pbar"; pb.innerHTML = "prime p: ";
function pickPrime(q){ q = parseInt(q); if(!(q >= 2)) return; const first = !els.local; if(first) pending = q; show("local"); if(!first) els.local.contentWindow.postMessage({p:q}, "*"); }
const list = [2,3,5,7,11,13,17,19,23]; PL.forEach(q => { if(list.indexOf(q) < 0) list.push(q); }); list.sort((x,y) => x-y);
const pbtns = []; let cur = P0;
function mark(){ pbtns.forEach(b => b.classList.toggle("on", parseInt(b.dataset.p) === cur)); }
list.forEach(q => { const b = document.createElement("button"); b.textContent = q; b.dataset.p = q;
  if(PL.indexOf(q) >= 0){ b.className = "div"; b.title = q + " divides |G|"; } else b.title = q + " does not divide |G|";
  b.addEventListener("click", () => { cur = q; mark(); pickPrime(q); }); pb.appendChild(b); pbtns.push(b); });
const note = document.createElement("span"); note.style.cssText = "color:#555;font-size:12px;margin-left:8px"; note.textContent = "(bold: divides |G|)  \u2192 p-local SH(G)\u1D9C"; pb.appendChild(note);
tabs.appendChild(pb);
show(VIEWS[0].id);
</script></body></html>
"""


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Subgroup lattice + Spec A(G) + p-local SH(G)^c in one HTML file",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=SL.LIST_TEXT)
    ap.add_argument("group", nargs="?", help="name, e.g. S4, D4, Z2xZ4, Q8, V4")
    ap.add_argument("--pres", help='presentation, e.g. "a,b | a^4, b^2, (ab)^2"')
    ap.add_argument("--gens", help='permutation generators, e.g. "(0 1 2),(0 1)"')
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", help="output HTML (default: <group>_all.html)")
    ap.add_argument("--prime", type=int, help="prime shown first in the p-local view (default: smallest divisor of |G|)")
    ap.add_argument("--heights", type=int, default=3, help="chromatic heights shown in the p-local view")
    ap.add_argument("--spec-primes", type=int, default=5, help="primes drawn in Spec A(G)")
    ap.add_argument("--no-pres", action="store_true")
    ap.add_argument("--max-cosets", type=int, default=200000)
    ap.add_argument("--labels", choices=["auto", "full", "compact"], default="auto")
    a = ap.parse_args()
    if a.list:
        print(SL.LIST_TEXT)
        return
    if a.pres:
        n, gens, names = SL.group_from_presentation(a.pres, a.max_cosets)
        spec = SL.Spec(n, gens, names)
        label = "<" + a.pres.strip().strip("<>") + ">"
        stem = "group"
    elif a.gens:
        spec = SL.parse_perm_gens(a.gens)
        label = f"<{a.gens}>"
        stem = "group"
    elif a.group:
        spec = SL.named_group(a.group)
        label = a.group.upper()
        stem = re.sub(r"\W+", "_", a.group)
    else:
        ap.error("give a group name, --pres or --gens (or --list)")
    out = a.out or f"{stem}_all.html"
    tmp = tempfile.mkdtemp(prefix="gspec_")
    f_lat, f_spec, f_comb, f_loc, f_bur = (os.path.join(tmp, x) for x in ("lat.html", "spec.html", "comb.html", "loc.html", "bur.html"))
    SL.analyse(spec, label, os.path.join(tmp, "lat.png"), plot=True, labels=a.labels, want_pres=not a.no_pres,
               html=f_lat, spec_out=None, spec_primes=a.spec_primes, spec_html=None, combined_html=None)
    print("\n--- p-local spectrum of SH(G)^c ---")
    data = ES.prepare(spec, label, want_pres=not a.no_pres)
    plist = data["plist"]
    p0 = a.prime or (plist[0] if plist else 2)
    ESL.write_html(f_loc, data, p0, max(1, a.heights))
    BS.write_html(f_bur, data)
    views = []
    for vid, title, path in (("lat", "Subgroup lattice", f_lat), ("bur", "Spec A(G) (Burnside ring)", f_bur),
                              ("local", "p-local SH(G)ᶜ", f_loc)):
        if os.path.exists(path):
            views.append(dict(id=vid, title=title, html=read(path)))
    nnorm = sum(1 for c in data["classes"] if c["normal"])
    page = (PAGE.replace("__VIEWS__", json.dumps(views, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__PLIST__", json.dumps(plist)).replace("__P0__", str(p0))
            .replace("__TITLE__", htmllib.escape(f"{label}: lattice, Spec A(G), p-local SH(G)"))
            .replace("__LABEL__", htmllib.escape(label)).replace("__ORDER__", str(data["G"]))
            .replace("__NCLS__", str(len(data["classes"]))).replace("__NNORM__", str(nnorm)))
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"\nAll-in-one HTML saved: {out}  ({os.path.getsize(out) // 1024} KB)")


if __name__ == "__main__":
    main()
