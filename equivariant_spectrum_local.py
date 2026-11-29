#!/usr/bin/env python3
"""
p-LOCAL Balmer spectrum of the G-equivariant stable homotopy category of a finite group G.

After the group (name, --pres or --gens) a prime p is chosen (--prime p, or asked for in the terminal).
Localising SH(G)^c at p keeps the primes containing the kernel, i.e. exactly
        P(H,p,n) = (Phi^H)^{-1} C(p,n),     H <= G up to conjugacy,  1 <= n <= infinity,
(with P(H,p,1) = P(H,q,1) the dense point of the class [H]).  So there is ONE TOWER PER CONJUGACY CLASS [H]:
        P(H,p,inf) < ... < P(H,p,3) < P(H,p,2) < P(H,*,1),
and the towers are linked by inclusions
        P(K,p,n+d) <= P(H,p,n)         if K is G-conjugate to a p-subnormal subgroup of H.

Facts used (Balmer-Sanders, Invent. Math. 208 (2017)):
  3.2   K <= H is p-subnormal  :<=>  O^p(K) = O^p(H)   (equivalently O^p(H) <= K <= H)
  6.9a  P(K,p,n) <= P(H,p,m)  =>  K is G-conjugate to a p-subnormal subgroup K^g of H; moreover g can be
        chosen with P_H(K^g,p,n) <= P_H(H,p,m) in SH(H)^c
  6.9b  if n = 1 then m = 1 and K ~_G H (the two primes are equal)
  6.11  K G-conjugate to a p-subnormal subgroup of H  =>  inclusion P(K,p,n) <= P(H,p,m) (for suitable n, m)
  8.2   p-subnormal tower K = K_0 < K_1 < ... < K_s = H of length s  =>  P(K,p,n) <= P(H,p,n-s) for n > s
  8.1   same finite n:  P(K,p,n) not<= P(H,p,n) unless H ~_G K  (so the shift is >= 1)
  BHNNNS 2019: H abelian:  P(K,p,n) <= P(H,p,m)  <=>  O^p(H) <= K and n >= m + rank_p(H/K).
The connected components of the picture are the classes with the same O^p(H) up to conjugacy.
(The topology on the set of these primes is added in a later step.)

Output:  <out>.png   static picture of the chosen prime
         <out>.html  interactive picture (drag points, pan, zoom; zooming out adds chromatic heights;
                     switch the prime in the page; click two points to test inclusion, with the
                     propositions used)

Usage:   python equivariant_spectrum_local.py S4 --prime 2
         python equivariant_spectrum_local.py --pres "a,b | a^4, b^2, (ab)^2"        (asks for p)
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subgroup_lattice as SL
import equivariant_spectrum as ES

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

CX, DYH = 100, 66
Y_INF, Y_TOP = 70, 150
R = 19


def is_prime(p):
    return p >= 2 and all(p % q for q in range(2, int(p ** 0.5) + 1))


def components(data, p):
    """classes grouped by [O^p(H)] (connected components), as ordered lists of class indices"""
    cl = data["classes"]
    op = data["op"].get(str(p), list(range(len(cl))))
    comp = {}
    for k in range(len(cl)):
        comp.setdefault(op[k], []).append(k)
    out = [sorted(ks, key=lambda k: (cl[k]["order"], k)) for ks in comp.values()]
    out.sort(key=lambda ks: (cl[ks[0]]["order"], ks[0]))
    return out, op


def layout(data, p, H):
    comps, op = components(data, p)
    xs, boxes, x = {}, [], 0
    for ks in comps:
        w = len(ks) * CX + 30
        boxes.append((x, w, ks))
        for i, k in enumerate(ks):
            xs[k] = x + 15 + CX * (i + 0.5)
        x += w + 40
    return xs, boxes, x - 40, op


def ny(n, H):
    if n == 0:
        return Y_INF
    return Y_TOP + (H + 1 - n) * DYH


# =====================================================================
#  static picture
# =====================================================================

def draw_png(out, data, p, H):
    cl = data["classes"]
    cols = SL.class_palette(len(cl))
    xs, boxes, W, op = layout(data, p, H)
    pad, dpi = 70, 80
    left = 190
    Ht = Y_TOP + H * DYH + 110
    W = max(W, 700)
    fig = plt.figure(figsize=((W + left + pad) / dpi, (Ht + 2 * pad + 40) / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-left, W + pad)
    ax.set_ylim(Ht + pad, -pad - 40)
    ax.axis("off")
    pt = 72.0 / dpi
    ax.text(-left + 10, -pad - 8, f"{p}-local Balmer spectrum of SH({data['label']})$^c$:  primes $P(H,{p},n)$,"
            f"  one tower per conjugacy class $[H]$", fontsize=14, fontweight="bold", va="center")

    def arrow(a, b, col, r1, r2, ls="-", lw=1.5, alpha=0.9, rad=0.0, z=2):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=col, lw=lw, alpha=alpha,
                                     linestyle=ls, shrinkA=(r1 + 1) * pt, shrinkB=(r2 + 2) * pt,
                                     connectionstyle=f"arc3,rad={rad}", zorder=z))

    for n in range(2, H + 2):
        ax.text(-left + 10, ny(n, H), f"height {n - 1}:  $P(H,{p},{n})$", fontsize=10, va="center", color="0.25")
    ax.text(-left + 10, ny(1, H), r"height 0:  $P(H,*,1)$  dense", fontsize=10, va="center", color="0.25")
    ax.text(-left + 10, ny(0, H), rf"height $\infty$:  $P(H,{p},\infty)$  closed", fontsize=10, va="center", color="0.25")
    for (x0, w, ks) in boxes:
        ax.add_patch(FancyBboxPatch((x0, Y_INF - 46), w, Ht - Y_INF + 40, boxstyle="round,pad=0,rounding_size=12",
                                    fc="#f6f7f9", ec="#c9cfd8", lw=1.1, zorder=0))
        top = cl[op[ks[0]]]["name"]
        ax.text(x0 + w / 2, Y_INF - 28, f"$O^{{{p}}}(H) \\sim$ {top}" if p in data["plist"] else f"$O^{{{p}}}(H)=H$",
                fontsize=9, ha="center", va="center", color="0.35")
    for k, c in enumerate(cl):
        x = xs[k]
        col = cols[k]
        arrow((x, ny(0, H)), (x, ny(H + 1, H)), "0.25", R, R, ls=(0, (1.2, 2.8)), lw=1.6)
        for n in range(H + 1, 1, -1):
            arrow((x, ny(n, H)), (x, ny(n - 1, H)), "0.25", R, R)
    for e in data["edges"]:
        if e["p"] != p:
            continue
        ls = (0, (1.5, 2.5)) if e["red"] else ("-" if e["lo"] == e["hi"] else (0, (5, 3)))
        d = e["hi"]
        for n in range(1, H + 2 - d):
            arrow((xs[e["k"]], ny(n + d, H)), (xs[e["l"]], ny(n, H)), "#555555", R, R, ls=ls, lw=1.3, alpha=0.75, rad=0.06, z=1)
        arrow((xs[e["k"]], ny(0, H)), (xs[e["l"]], ny(0, H)), "#555555", R, R, ls=ls, lw=1.3, alpha=0.75, rad=-0.22 if abs(xs[e["k"]] - xs[e["l"]]) > 1.5 * CX else 0.0, z=1)
    for k, c in enumerate(cl):
        x, col, tc = xs[k], cols[k], SL.text_on(cols[k])
        ax.add_patch(Circle((x, ny(0, H)), R, fc=col, ec="black", lw=2.5, zorder=5))
        ax.text(x, ny(0, H), r"$\infty$", ha="center", va="center", fontsize=10, color=tc, zorder=6)
        for n in range(2, H + 2):
            ax.add_patch(Circle((x, ny(n, H)), R, fc=col, ec="black", lw=1.7, ls=(0, (1, 2.2)), zorder=5))
            ax.text(x, ny(n, H), str(n), ha="center", va="center", fontsize=9, color=tc, zorder=6)
        ax.add_patch(Circle((x, ny(1, H)), R + 2, fc=col, ec="black", lw=2.2, ls=(0, (4, 2.5)), zorder=5))
        ax.text(x, ny(1, H), "1", ha="center", va="center", fontsize=9, color=tc, zorder=6)
        ax.text(x, ny(1, H) + 40, f"{c['name']}", ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x, ny(1, H) + 57, f"|H|={c['order']}, {c['size']} conj.", ha="center", va="center", fontsize=8, color="0.35")
    note = ("Node label = chromatic integer n (height n-1).  Dashed outline: dense point P(H,*,1);  dotted: P(H,p,n), 2<=n<inf;  solid: "
            "closed point P(H,p,inf).  Colour = conjugacy class.\nArrows are inclusions P -> Q (P subset Q).  Arrows between towers: "
            "P(K,p,n+d) -> P(H,p,n) when K is G-conjugate to a p-subnormal subgroup of H (BS 6.9a, 6.11);\nshift d = l(K,H) "
            "(shortest subnormal chain with cyclic quotients; rank_p(H/K) for abelian H).  Boxes = components (same O^p(H) up to conjugacy).")
    ax.text(-left + 10, Ht + pad - 4, note, fontsize=9, va="bottom", color="0.2")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"Static picture saved: {out}")


# =====================================================================
#  interactive HTML
# =====================================================================

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>p-local Balmer spectrum of the equivariant stable homotopy category</title>
<style>
 body{font-family:Segoe UI,Arial,sans-serif;margin:12px;color:#222}
 h1{font-size:19px;margin:0 0 6px} h2{font-size:15px;margin:14px 0 4px}
 #bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0;padding:7px 10px;background:#f3f5f8;border:1px solid #d5dbe3;border-radius:6px}
 #pquick button.div{font-weight:700;border:2px solid #333} #pquick button.on{background:#1565c0;color:#fff;border-color:#1565c0}
 #bar button,#bar input{font-size:14px;padding:3px 9px} #bar input{width:58px}
 .hint{color:#555;font-size:13px}
 #info{min-height:3.6em;margin:6px 0;padding:8px 12px;border:1px solid #d5dbe3;border-radius:6px;background:#fff;line-height:1.5;font-size:14px}
 #info .yes{color:#0a7d2a;font-weight:700} #info .no{color:#b3261e;font-weight:700} #info .open{color:#9a6700;font-weight:700}
 #info .ref{color:#1a4f9c;font-size:13px}
 .node.up{filter:drop-shadow(0 0 5px #ef6c00)} .arrow.hl{stroke:#ef6c00 !important;opacity:1 !important}
 #hov{position:absolute;left:8px;top:8px;max-width:400px;max-height:55%;overflow:auto;background:#fffbf3;border:1.5px solid #ef6c00;border-radius:6px;padding:6px 10px;font-size:12.5px;line-height:1.45;display:none;pointer-events:none;z-index:5;box-shadow:0 2px 6px rgba(0,0,0,.15)}
 #view{border:1px solid #cfd6df;border-radius:6px;background:#fff;height:74vh;position:relative;overflow:hidden}
 svg{width:100%;height:100%;display:block;touch-action:none;cursor:grab} svg.panning{cursor:grabbing}
 .node{cursor:move} .arrow{fill:none;stroke-linecap:round}
 svg.dim .arrow:not(.hl):not(.sel){opacity:.06} svg.dim .node:not(.hl){opacity:.2} .arrow.sel{stroke-width:4.5px;opacity:1}
 svg text{font-family:Segoe UI,"Segoe UI Symbol","Cambria Math",Arial,sans-serif;pointer-events:none}
 .legend span{display:inline-block;margin-right:16px;font-size:13px;vertical-align:middle}
 svg:not(.allrho) .rho-mid:not(.sel){display:none} .arrow.rho.sel{stroke-width:3.4px;opacity:1}
 svg.hideimp .implied{display:none}
 .notes{font-size:13px;line-height:1.55;color:#333;max-width:1150px}
</style></head><body>
<h1>p-local Balmer spectrum of SH(__LABEL__)<sup>c</sup> &mdash; one tower per conjugacy class of subgroups</h1>
<div id="bar">
 prime p: <span id="pquick"></span> <span class="hint">(bold: divides |G|)</span>
 <button id="zin">Zoom +</button><button id="zout">Zoom &minus;</button><button id="fit">Fit</button>
 <label>heights <input id="nh" type="number" min="1" max="__MAXH__" value="__H0__"></label><button id="go">Go</button>
 <label title="inclusions that follow by composing two others (dotted) are hidden"><input type="checkbox" id="hideimp"> hide implied inclusions</label>
 <label title="draw the comparison map for every height n &ge; 2"><input type="checkbox" id="allrho"> &rho; at all heights</label>
 <button id="reset">Reset layout</button><button id="clear">Clear selection</button>
</div>
<div class="hint">Choose a prime p (primes dividing |G| are listed; for other primes all copies are disconnected) &middot; drag points &middot; drag background to pan &middot; wheel zooms (zooming out adds chromatic heights)
 &middot; click two points to test inclusion (the propositions used are cited) &middot; hover a point: all primes containing it are highlighted and listed, with the inclusion arrows in orange &middot; below the towers: Spec A(G) localised at p with the comparison map &rho; (purple dashed arrows).</div>
<div id="info"></div>
<div id="view"><div id="hov"></div><svg id="svg"></svg></div>
<div class="legend" style="margin-top:8px">
 <span><svg width="26" height="18" style="display:inline"><circle cx="13" cy="9" r="8" fill="#ddd" stroke="#000" stroke-width="2" stroke-dasharray="3 2"/></svg> dense point P(H,*,1)</span>
 <span><svg width="26" height="18" style="display:inline"><circle cx="13" cy="9" r="8" fill="#ddd" stroke="#000" stroke-width="1.8" stroke-dasharray="1 2.4" stroke-linecap="round"/></svg> P(H,p,n), 2 &le; n &lt; &infin;</span>
 <span><svg width="26" height="18" style="display:inline"><circle cx="13" cy="9" r="8" fill="#ddd" stroke="#000" stroke-width="2.6"/></svg> closed point P(H,p,&infin;)</span>
 <span>arrow P &rarr; Q: inclusion P &sub; Q</span>
 <span><svg width="34" height="14" style="display:inline"><line x1="2" y1="7" x2="30" y2="7" stroke="#555" stroke-width="1.5" stroke-dasharray="2 3"/></svg> implied by composition of two others</span>
 <span><svg width="34" height="14" style="display:inline"><line x1="2" y1="7" x2="30" y2="7" stroke="#555" stroke-width="1.8"/></svg> between towers, shift d = l(K,H)</span>
 <span><svg width="34" height="14" style="display:inline"><line x1="2" y1="7" x2="30" y2="7" stroke="#7b1fa2" stroke-width="1.8" stroke-dasharray="5 3"/></svg> comparison map &rho;: SH(G)<sup>c</sup> &rarr; Spec A(G)</span>
 <span>colour = conjugacy class (pie: several classes share the closed point)</span>
</div>
<div class="notes">
<h2>What the picture shows</h2>
Localising SH(G)<sup>c</sup> at p keeps the primes P(H,p,n) = (&Phi;<sup>H</sup>)<sup>&minus;1</sup>(C(p,n)), 1 &le; n &le; &infin; (n = 1: the dense point P(H,*,1), the same for all primes).
Since P(H,p,m) = P(K,p,n) iff K ~<sub>G</sub> H and m = n, there is one tower P(H,p,&infin;) &sub; &hellip; &sub; P(H,p,2) &sub; P(H,*,1) for every conjugacy class [H].
<b>Inclusions between towers</b> (Balmer&ndash;Sanders, Invent. Math. 208 (2017)):
<b>3.2</b> K &le; H is <i>p-subnormal</i> if O<sup>p</sup>(K) = O<sup>p</sup>(H) (equivalently O<sup>p</sup>(H) &le; K &le; H).
<b>6.9(a)</b> P(K,p,n) &sub; P(H,p,m) forces K to be G-conjugate to a p-subnormal subgroup K<sup>g</sup> of H, and g can be chosen with P<sub>H</sub>(K<sup>g</sup>,p,n) &sub; P<sub>H</sub>(H,p,m) in SH(H)<sup>c</sup>.
<b>6.9(b)</b> If n = 1 then m = 1 and K ~<sub>G</sub> H (the two primes coincide).
<b>8.2</b> If K admits a p-subnormal tower to H of length s (K = K<sub>0</sub> &lhd; K<sub>1</sub> &lhd; &hellip; &lhd; K<sub>s</sub> = H, each of index p), then P(K,p,n) &sub; P(H,p,n&minus;s) for all n &gt; s: the chromatic shift is at most s. <b>8.1</b> For the same finite n, P(K,p,n) &nsube; P(H,p,n) unless H ~<sub>G</sub> K (then the primes coincide): the shift is at least 1.
<b>6.11</b> Conversely, if K is G-conjugate to a p-subnormal subgroup of H, there are inclusions P(K,p,n) &sub; P(H,p,m) (e.g. n = &infin;), with the chromatic shift d: if K &lhd; H has index p then P(K,p,n+1) &sub; P(H,p,n);
for abelian H the shift is d = rank<sub>p</sub>(H/K) (Barthel&ndash;Hausmann&ndash;Naumann&ndash;Nikolaus&ndash;Noel&ndash;Stapleton, Thm 2.3: P(K,n) &sub; P(H,m) &hArr; K &le; H, H/K a p-group and n &ge; m + rk<sub>p</sub>(H/K)). In general d = l(K,H), the length of the shortest subnormal chain K = K<sub>0</sub> &lhd; &hellip; &lhd; K<sub>r</sub> = H with cyclic quotients (for abelian H/K this is exactly the rank), and every arrow here uses this d.
The components of the picture (boxes) are the classes with the same O<sup>p</sup>(H) up to conjugacy; for p &nmid; |G| every O<sup>p</sup>(H) = H, so the towers are pairwise unrelated.
<h2>The comparison map to Spec A(G)</h2>
Below the towers the picture shows Spec A(G) localised at p: the generic points p(H,0) (the minimal primes, one per conjugacy class) and the closed points p(H,p) (one per component, since p(H,p) = p(K,p) iff O<sup>p</sup>(H) ~<sub>G</sub> O<sup>p</sup>(K), Dress).
The comparison map &rho;<sub>SH(G)<sup>c</sup></sub>: Spc(SH(G)<sup>c</sup>) &rarr; Spec(A(G)) is inclusion-reversing. It sends P(H,p,1) = P(H,0,1) to p(H,0) and it sends P(H,p,n) to p(H,p) for n &gt; 1 (Balmer&ndash;Sanders; &rho; is Balmer's comparison map for the endomorphism ring of the unit).
So &rho; collapses each tower except its dense point onto the closed point of its component; by default only n = 1 and n = &infin; are drawn (check &ldquo;&rho; at all heights&rdquo; for the rest; selecting a point always shows its image).
<h2>References</h2>
P. Balmer, <i>Spectra, spectra, spectra &ndash; tensor triangular spectra versus Zariski spectra of endomorphism rings</i>, Algebr. Geom. Topol. 10 (2010) &middot; A. Dress, <i>A characterisation of solvable groups</i>, Math. Z. 110 (1969) &middot;
P. Balmer, B. Sanders, <i>The spectrum of the equivariant stable homotopy category of a finite group</i>, Invent. Math. 208 (2017) &middot;
T. Barthel, M. Hausmann, N. Naumann, T. Nikolaus, J. Noel, N. Stapleton, <i>The Balmer spectrum of the equivariant homotopy category of a finite abelian group</i>, Invent. Math. 216 (2019) &middot;
N. Kuhn, C. Lloyd, <i>Chromatic fixed point theory and the Balmer spectrum for extraspecial 2-groups</i> (2020) &middot;
M. Hopkins, J. Smith, <i>Nilpotence and stable homotopy theory II</i>, Ann. of Math. 148 (1998).
</div>
<script>
(function(){
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const CX = __CX__, DYH = __DYH__, Y_INF = __YINF__, Y_TOP = __YTOP__, R = __R__;
function el(tag, attrs, parent){ const e = document.createElementNS(NS, tag);
  for(const k in attrs) e.setAttribute(k, attrs[k]); if(parent) parent.appendChild(e); return e; }
function clearEl(g){ while(g.firstChild) g.removeChild(g.firstChild); }
function textOn(hex){ const c = [1,3,5].map(i => parseInt(hex.substr(i,2),16)); return 0.299*c[0] + 0.587*c[1] + 0.114*c[2] > 135 ? "#000" : "#fff"; }
const PR = []; for(let i=2;PR.length<40;i++){ if(isPrime(i)) PR.push(i); }
function isPrime(p){ if(p < 2 || p !== Math.floor(p)) return false; for(let q=2;q*q<=p;q++) if(p % q === 0) return false; return true; }

const svg = document.getElementById("svg"), defs = el("defs", {}, svg), world = el("g", {}, svg);
const gBg = el("g", {}, world), gLab = el("g", {}, world), gArr = el("g", {}, world), gNode = el("g", {}, world);
function marker(id, color, size){ const mk = el("marker", {id, markerWidth:size+2, markerHeight:size+2, refX:size-1, refY:(size+2)/2, orient:"auto", markerUnits:"userSpaceOnUse"}, defs);
  el("path", {d:`M0,0.5 L${size},${(size+2)/2} L0,${size+1.5} z`, fill:color}, mk); }
marker("mt", "#333", 9); marker("mc", "#555", 9); marker("mr", "#7b1fa2", 9);
const view = {tx:0, ty:0, s:1};
function applyView(){ world.setAttribute("transform", `translate(${view.tx},${view.ty}) scale(${view.s})`); }
function rect(){ return svg.getBoundingClientRect(); }
function toWorld(e){ const r = rect(); return {x:(e.clientX-r.left-view.tx)/view.s, y:(e.clientY-r.top-view.ty)/view.s}; }

let p = D.p0, H = D.h0, lastS = 1, built = false;
let spSel = null;
const noff = {}; let nodes = {}, allNodes = [], allArrows = [], sel = [], drag = null, pan = null;
const ny = n => n === 0 ? Y_INF : Y_TOP + (H + 1 - n)*DYH;
const inG = q => D.plist.indexOf(q) >= 0;
const opOf = k => inG(p) ? D.op[String(p)][k] : k;

function arrowPath(a, b, bend, r1, r2){
  const dx=b.x-a.x, dy=b.y-a.y, L=Math.hypot(dx,dy)||1;
  const cx=(a.x+b.x)/2 + dy/L*bend*L, cy=(a.y+b.y)/2 - dx/L*bend*L;
  const u1x=cx-a.x, u1y=cy-a.y, l1=Math.hypot(u1x,u1y)||1, u2x=b.x-cx, u2y=b.y-cy, l2=Math.hypot(u2x,u2y)||1;
  return `M${(a.x+u1x/l1*(r1+2)).toFixed(1)},${(a.y+u1y/l1*(r1+2)).toFixed(1)} Q${cx.toFixed(1)},${cy.toFixed(1)} ${(b.x-u2x/l2*(r2+3)).toFixed(1)},${(b.y-u2y/l2*(r2+3)).toFixed(1)}`; }
function updateArrow(A){ A.el.setAttribute("d", arrowPath(A.a, A.b, A.bend || 0, A.a.r, A.b.r)); }
function addArrow(a, b, o){
  const e = el("path", {class:"arrow", fill:"none", "stroke-linecap":"round", stroke:o.stroke, "stroke-width":o.w || 1.8, "marker-end":o.marker,"stroke-dasharray":o.dash || null, opacity:o.op || 0.95}, gArr);
  if(o.dash) e.setAttribute("stroke-dasharray", o.dash);
  if(o.title){ const t = el("title", {}, e); t.textContent = o.title; }
  if(o.cls) e.setAttribute("class", "arrow " + o.cls);
  const A = {a, b, el:e, bend:o.bend, cross:!!o.cross, e:o.edge, k:o.k}; a.arrows.push(A); b.arrows.push(A); allArrows.push(A); updateArrow(A); return A; }
function setPos(nd, x, y){ nd.x = x; nd.y = y; nd.g.setAttribute("transform", `translate(${x},${y})`); nd.arrows.forEach(updateArrow); }
function startDrag(e, nd){ if(e.button > 0) return; e.stopPropagation(); const w = toWorld(e);
  drag = {nd, ox:w.x-nd.x, oy:w.y-nd.y, sx:e.clientX, sy:e.clientY, moved:false};
  if(nd.g.setPointerCapture) try{ nd.g.setPointerCapture(e.pointerId); }catch(_){} }
svg.addEventListener("pointerdown", e => { if(drag || e.button > 0) return; pan = {x:e.clientX, y:e.clientY, tx:view.tx, ty:view.ty}; svg.classList.add("panning"); });
window.addEventListener("pointermove", e => {
  if(drag){ if(Math.abs(e.clientX-drag.sx) + Math.abs(e.clientY-drag.sy) > 4) drag.moved = true;
    if(drag.moved){ const w = toWorld(e), nd = drag.nd; setPos(nd, w.x-drag.ox, w.y-drag.oy); noff[nd.k+"|"+nd.n] = [nd.x-nd.bx, nd.y-nd.by]; } }
  else if(pan){ view.tx = pan.tx + e.clientX - pan.x; view.ty = pan.ty + e.clientY - pan.y; applyView(); } });
window.addEventListener("pointerup", () => { const d = drag; drag = null; pan = null; svg.classList.remove("panning"); if(d && !d.moved) (d.nd.sp ? clickSp(d.nd) : clickNode(d.nd)); });
function zoomAt(mx, my, f){ const s2 = Math.min(4, Math.max(0.02, view.s*f)), r = s2/view.s;
  view.tx = mx - (mx-view.tx)*r; view.ty = my - (my-view.ty)*r; view.s = s2; applyView(); autoExtend(); }
svg.addEventListener("wheel", e => { e.preventDefault(); const r = rect(); zoomAt(e.clientX-r.left, e.clientY-r.top, Math.exp(-e.deltaY*0.0016)); }, {passive:false});

// ---------------------------------------------------------------- components & build
function comps(){ const m = {}; D.classes.forEach((c,k) => { (m[opOf(k)] = m[opOf(k)] || []).push(k); });
  const out = Object.values(m).map(ks => ks.sort((a,b) => D.classes[a].order - D.classes[b].order || a-b));
  out.sort((a,b) => D.classes[a[0]].order - D.classes[b[0]].order || a[0]-b[0]); return out; }
const nOf = nd => nd.n === 0 ? Infinity : nd.n;
const nameC = k => D.classes[k].name;
function nm(a){ return a.n === 1 ? `P(${nameC(a.k)},*,1)` : `P(${nameC(a.k)},${p},${a.n === 0 || a.n === Infinity ? "∞" : a.n})`; }
function build(newP, newH){
  p = newP; H = Math.min(D.maxh, Math.max(1, newH));
  [gBg, gLab, gArr, gNode].forEach(clearEl); nodes = {}; allNodes = []; allArrows = [];
  const cs = comps(); let x = 0, xs = {}, boxes = [];
  cs.forEach(ks => { const w = ks.length*CX + 30; boxes.push({x, w, ks}); ks.forEach((k,i) => { xs[k] = x + 15 + CX*(i+0.5); }); x += w + 40; });
  const YS1 = Y_TOP + H*DYH + 190, YS2 = YS1 + 105;
  const W = x - 40, Ht = YS2 + 85;
  boxes.forEach(b => { el("rect", {x:b.x, y:Y_INF-46, width:b.w, height:Ht-Y_INF+30, rx:12, fill:"#f6f7f9", stroke:"#c9cfd8", "stroke-width":1.1}, gBg);
    const t = el("text", {x:b.x+b.w/2, y:Y_INF-28, "text-anchor":"middle", "font-size":12, fill:"#555"}, gLab);
    t.textContent = inG(p) ? `O^${p}(H) ~ ${nameC(opOf(b.ks[0]))}` : `O^${p}(H) = H`; });
  for(let n=2;n<=H+1;n++){ const t = el("text", {x:-20, y:ny(n)+4, "text-anchor":"end", "font-size":13, fill:"#444"}, gLab); t.textContent = `height ${n-1}:  P(H,${p},${n})`; }
  let tr = el("text", {x:-20, y:YS1+4, "text-anchor":"end", "font-size":13, fill:"#7b1fa2"}, gLab); tr.textContent = `Spec A(G): closed points p(H,${p})`;
  tr = el("text", {x:-20, y:YS2+4, "text-anchor":"end", "font-size":13, fill:"#7b1fa2"}, gLab); tr.textContent = "Spec A(G): generic points p(H,0)";
  let t0 = el("text", {x:-20, y:ny(1)+4, "text-anchor":"end", "font-size":13, fill:"#444"}, gLab); t0.textContent = "height 0:  P(H,*,1)  dense";
  t0 = el("text", {x:-20, y:ny(0)+4, "text-anchor":"end", "font-size":13, fill:"#444"}, gLab); t0.textContent = `height ∞:  P(H,${p},∞)  closed`;
  D.classes.forEach((c,k) => {
    const col = D.colors[k], tc = textOn(col);
    for(let n=0;n<=H+1;n++){ if(n === 1) { }
      const bx = xs[k], by = ny(n), o = noff[k+"|"+n] || [0,0], r = n === 1 ? R+2 : R;
      const g = el("g", {class:"node", transform:`translate(${bx+o[0]},${by+o[1]})`}, gNode);
      const nd = {k, n, x:bx+o[0], y:by+o[1], bx, by, g, arrows:[], r};
      nd.ring = el("circle", {r:r+7, fill:"none", stroke:"#1565c0", "stroke-width":4, display:"none"}, g);
      if(n === 0) el("circle", {r, fill:col, stroke:"#000", "stroke-width":3}, g);
      else if(n === 1) el("circle", {r, fill:col, stroke:"#000", "stroke-width":2.6, "stroke-dasharray":"5 3"}, g);
      else el("circle", {r, fill:col, stroke:"#000", "stroke-width":1.9, "stroke-dasharray":"1 3", "stroke-linecap":"round"}, g);
      const tx = el("text", {x:0, y:5, "text-anchor":"middle", "font-size":13, fill:tc}, g); tx.textContent = n === 0 ? "∞" : String(n);
      const ti = el("title", {}, g);
      ti.textContent = n === 1 ? `P(H,*,1) = P(H,p,1), H = ${c.name}: dense point of this tower` :
        n === 0 ? `P(H,${p},∞), H = ${c.name}: closed point` : `P(H,${p},${n}) = (Φ^H)^-1 C(${p},${n}), H = ${c.name}, chromatic height ${n-1}`;
      g.addEventListener("pointerdown", e => startDrag(e, nd));
      g.addEventListener("pointerenter", () => hover(nd, true)); g.addEventListener("pointerleave", () => hover(nd, false));
      allNodes.push(nd); nodes[k+"|"+n] = nd; }
    const lab = el("text", {x:xs[k], y:ny(1)+42, "text-anchor":"middle", "font-size":14, "font-weight":700, fill:"#222"}, gLab); lab.textContent = `${c.name}`;
    const l2 = el("text", {x:xs[k], y:ny(1)+59, "text-anchor":"middle", "font-size":11, fill:"#666"}, gLab); l2.textContent = `|H|=${c.order}, ${c.size} conj.${c.normal ? ", normal" : ""}`;
    addArrow(nodes[k+"|0"], nodes[k+"|"+(H+1)], {stroke:"#444", marker:"url(#mt)", dash:"1.5 5", w:2, k});
    for(let n=H+1;n>=2;n--) addArrow(nodes[k+"|"+n], nodes[k+"|"+(n-1)], {stroke:"#444", marker:"url(#mt)", w:1.8, k}); });
  D.edges.forEach(e => { if(e.p !== p) return; const d = e.hi, dash = e.red ? "2 3" : (e.lo === e.hi ? null : "6 3");
    const ttl = `${nameC(e.k)} → ${nameC(e.l)}: K is G-conjugate to a ${p}-subnormal subgroup of H (BS 6.9a, 6.11); P(K,${p},n+${d}) ⊂ P(H,${p},n)` + (e.lo === e.hi ? "" : "  (shift d only an upper bound)");
    const st = {stroke:"#555", marker:"url(#mc)", w:e.red ? 1.2 : 1.5, op:e.red ? 0.5 : 0.75, dash, cross:true, bend:e.red ? 0.1 : 0.05, title:ttl + (e.red ? "  [implied: composite of two other inclusions]" : ""), edge:e, cls:e.red ? "implied" : null};
    for(let n=1;n+d<=H+1;n++) addArrow(nodes[e.k+"|"+(n+d)], nodes[e.l+"|"+n], st);
    addArrow(nodes[e.k+"|0"], nodes[e.l+"|0"], Object.assign({}, st, {bend: Math.abs(xs[e.k]-xs[e.l]) > 1.5*CX ? 0.22 : 0})); });
  // ---- Spec A(G) localised at p and the comparison map rho
  const mkSp = (key, k, n, x, y, cols, label, ttl) => { const o = noff[k+"|"+n] || [0,0], r = 17;
    const g = el("g", {class:"node", transform:`translate(${x+o[0]},${y+o[1]})`}, gNode);
    const nd = {k, n, x:x+o[0], y:y+o[1], bx:x, by:y, g, arrows:[], r, sp:true, key, cols};
    nd.ring = el("circle", {r:r+7, fill:"none", stroke:"#1565c0", "stroke-width":4, display:"none"}, g);
    const closed = key[0] === "c";
    if(cols.length === 1) el("circle", {r, fill:cols[0], stroke:"#000", "stroke-width":closed ? 2.6 : 2, "stroke-dasharray":closed ? null : "5 3"}, g);
    else { cols.forEach((c,i) => { const a0 = 2*Math.PI*i/cols.length - Math.PI/2, a1 = 2*Math.PI*(i+1)/cols.length - Math.PI/2;
        el("path", {d:`M0,0 L${r*Math.cos(a0)},${r*Math.sin(a0)} A${r},${r} 0 ${cols.length === 2 ? 0 : 0} 1 ${r*Math.cos(a1)},${r*Math.sin(a1)} z`, fill:c, stroke:"#000", "stroke-width":0.6}, g); });
      el("circle", {r, fill:"none", stroke:"#000", "stroke-width":2.6}, g);
      const m = el("text", {x:r+4, y:-r+4, "font-size":11, fill:"#333"}, gLab); m.setAttribute("transform", `translate(${x},${y})`); m.textContent = "×" + cols.length; }
    const ti = el("title", {}, g); ti.textContent = ttl;
    g.addEventListener("pointerdown", e => startDrag(e, nd));
    g.addEventListener("pointerenter", () => hover(nd, true)); g.addEventListener("pointerleave", () => hover(nd, false));
    allNodes.push(nd); nodes[key] = nd; return nd; };
  boxes.forEach((b, bi) => { const k0 = b.ks[0], cols = b.ks.map(k => D.colors[k]), names = b.ks.map(nameC).join(", ");
    const cn = mkSp("c"+bi, -1-bi, "c", b.x + b.w/2, YS1, cols, "", `p(H,${p}), H ∈ {${names}}  =  {x ∈ A(G) : φ_H(x) ∈ ${p}Z};  O^${p}(H) ~ ${nameC(opOf(k0))}`);
    b.ks.forEach(k => { const c = D.classes[k];
      const gn = mkSp("g"+k, k, "g", xs[k], YS2, [D.colors[k]], "", `p(H,0) = ker φ_H, H = ${c.name}`);
      const gl = el("text", {x:xs[k], y:YS2+36, "text-anchor":"middle", "font-size":12, "font-weight":700, fill:"#222"}, gLab); gl.textContent = `p(${c.name},0)`;
      addArrow(gn, cn, {stroke:"#888", marker:"url(#mc)", w:1.3, op:0.8, cross:true, bend:0, title:`p(${c.name},0) ⊂ p(${c.name},${p})`});
      const a1 = addArrow(nodes[k+"|1"], gn, {stroke:"#7b1fa2", marker:"url(#mr)", w:1.6, dash:"6 3", op:0.85, cross:true, bend:0.1, cls:"rho", title:`ρ(P(${c.name},*,1)) = p(${c.name},0)`});
      nodes[k+"|1"].rho = a1;
      const a0 = addArrow(nodes[k+"|0"], cn, {stroke:"#7b1fa2", marker:"url(#mr)", w:1.6, dash:"6 3", op:0.85, cross:true, bend:-0.05, cls:"rho", title:`ρ(P(${c.name},${p},∞)) = p(${c.name},${p})`});
      nodes[k+"|0"].rho = a0;
      for(let n=2;n<=H+1;n++){ const am = addArrow(nodes[k+"|"+n], cn, {stroke:"#7b1fa2", marker:"url(#mr)", w:1.2, dash:"6 3", op:0.6, cross:true, bend:-0.05, cls:"rho rho-mid", title:`ρ(P(${c.name},${p},${n})) = p(${c.name},${p})`});
        nodes[k+"|"+n].rho = am; } }); });
  spSel = spSel && nodes[spSel.key] ? nodes[spSel.key] : null;
  sel = sel.map(s => nodes[s.k+"|"+s.n]).filter(Boolean); refresh();
  return {W, Ht}; }
function rhoName(k, n){ return n === 1 ? `p(${nameC(k)},0)` : `p(${nameC(k)},${p})`; }
function clickSp(nd){ sel = []; spSel = nd; refresh(); }
function nOfS(n){ return n.sp ? 0 : (n.n === 0 ? 1e9 : n.n); }
function nmAny(n){ return n.sp ? (n.key[0] === "g" ? `p(${nameC(n.k)},0)` : `p(H,${p}) [${comps()[-1-n.k].map(nameC).join(", ")}]`) : nm(n); }
function hover(nd, on){ svg.classList.toggle("dim", on); allNodes.forEach(n => n.g.classList.remove("hl","up")); allArrows.forEach(A => A.el.classList.remove("hl"));
  const hv = document.getElementById("hov"); if(!on){ hv.style.display = "none"; return; }
  nd.g.classList.add("hl");
  // primes containing nd: every Q with nd ⊆ Q (decided by the inclusion rule), plus everything reachable along drawn arrows
  const up = new Set(); allNodes.forEach(n => { if(n !== nd && !(n.sp || nd.sp) && incl(nd, n).st === "yes") up.add(n); });
  const seen = new Set([nd]), queue = [nd];
  while(queue.length){ const x = queue.shift(); x.arrows.forEach(A => { if(A.a !== x || A.temp || (A.el.classList.contains("rho"))) return; A.el.classList.add("hl");
    if(!seen.has(A.b)){ seen.add(A.b); up.add(A.b); queue.push(A.b); } }); }
  up.forEach(n => n.g.classList.add("hl","up"));
  const L = [...up].sort((x,y) => (x.sp - y.sp) || (x.k - y.k) || (nOfS(y) - nOfS(x))).map(n => nmAny(n));
  hv.innerHTML = `<b>${nmAny(nd)}</b> is contained in ${L.length} other prime${L.length === 1 ? "" : "s"}` + (L.length ? ":<br>" + L.join(", ") : " (it is a maximal point here)") +
    `<br><span style="color:#777">orange arrows: inclusions along drawn arrows</span>`;
  hv.style.display = "block"; }

// ---------------------------------------------------------------- inclusion test, with references
const REF = {
  b: "Balmer–Sanders 6.9(b)", a: "Balmer–Sanders 6.9(a)", s: "Balmer–Sanders 3.2 (p-subnormal: O^p(K) = O^p(H))", c: "Balmer–Sanders 6.11",
  ab: "Barthel–Hausmann–Naumann–Nikolaus–Noel–Stapleton (H abelian: d = rank_p(H/K))", ip: "Balmer–Sanders Thm 8.2 with s = 1", t82: "Balmer–Sanders Thm 8.2 (p-subnormal tower of length s: P(K,p,n) ⊆ P(H,p,n−s) for n > s)", p81: "Balmer–Sanders Prop 8.1 (same finite n: P(K,p,n) ⊄ P(H,p,n) unless H ~ K)" };
function incl(A, B){
  const a = nm(A), b = nm(B), nA = nOf(A), nB = nOf(B);
  if(A.k === B.k && nA === nB) return {st:"yes", why:"it is the same point.", ref:[]};
  if(nA === 1) return {st:"no", why:`${a} is a dense point: by 6.9(b), n = 1 forces m = 1 and K ~ H, i.e. the primes are equal.`, ref:[REF.b]};
  if(A.k === B.k){ if(nA >= nB) return {st:"yes", why:`same tower: P(H,${p},n) ⊆ P(H,${p},m) for n ≥ m (chromatic tower of SH^c, Hopkins–Smith).`, ref:["Hopkins–Smith / Balmer"]};
    return {st:"no", why:`same tower: P(H,${p},n) ⊆ P(H,${p},m) needs n ≥ m.`, ref:["Hopkins–Smith / Balmer"]}; }
  const r = D.rel[p+":"+A.k+":"+B.k], oa = opOf(A.k), ob = opOf(B.k);
  if(!r){ const why = oa !== ob ? `O^${p}(${nameC(A.k)}) ~ ${nameC(oa)} but O^${p}(${nameC(B.k)}) ~ ${nameC(ob)} are not conjugate, so no conjugate of K is p-subnormal in H; by 6.9(a) there is no inclusion (the two towers lie in different components).`
      : `no conjugate of ${nameC(A.k)} is p-subnormal in ${nameC(B.k)} (it must contain O^${p}(${nameC(B.k)}) up to conjugacy); by 6.9(a) there is no inclusion.`;
    return {st:"no", why, ref:[REF.a, REF.s]}; }
  const lo = r[0], hi = r[1], ex = lo === hi, sLen = Math.round(Math.log(D.classes[B.k].order / D.classes[A.k].order) / Math.log(p));
  const sh = ex ? `the chromatic shift is d = ${hi}` : `the chromatic shift satisfies 1 ≤ d ≤ ${hi}`;
  const tower = `K^g admits a ${p}-subnormal tower to H of length s = ${sLen}`;
  const refs = [REF.s, REF.t82, REF.p81].concat(ex && hi < sLen ? [REF.ab] : []);
  const base = `K = ${nameC(A.k)} is G-conjugate to a p-subnormal subgroup of H = ${nameC(B.k)} (O^${p}(K^g) = O^${p}(H)); ${tower}, so by Thm 8.2 P(K,${p},n) ⊆ P(H,${p},n−${sLen}) for n > ${sLen}` + (hi < sLen ? `; ${sh} (sharper than s: cyclic-quotient chains)` : `; ${sh}`) + ". By Prop 8.1 d ≥ 1 (no inclusion for the same finite n since K ≁ H).";
  if(nA === Infinity) return {st:"yes", why:`${base} For n = ∞ the inclusion P(K,${p},∞) ⊆ P(H,${p},m) holds for every m.`, ref:[REF.s, REF.c, REF.t82]};
  if(nB === Infinity) return {st:"no", why:`P(K,${p},n) ⊆ P(H,${p},∞) would need n ≥ ∞ (an inclusion forces n ≥ m).`, ref:[REF.a]};
  if(nA >= nB + hi) return {st:"yes", why:`${base} Here ${nA} ≥ ${nB} + ${hi}.`, ref:refs};
  if(nA < nB + lo) return {st:"no", why:(nA === nB ? `Same finite n = ${nA} for non-conjugate K, H: Prop 8.1 excludes the inclusion.` : `${base} One needs n ≥ ${nB} + ${lo}, but ${nA} < ${nB+lo}.`), ref: nA === nB ? [REF.p81] : refs};
  return {st:"open", why:`${base} Here ${nA} lies between ${nB}+${lo} and ${nB}+${hi}−1: Prop 8.1 gives only d ≥ 1 and Thm 8.2 only d ≤ ${hi}; for non-abelian ${nameC(B.k)} the exact shift is not determined by the known theorems.`, ref:refs}; }

function describe(nd){ const c = D.classes[nd.k];
  const head = nd.n === 1 ? `P(H,*,1) = P(H,p,1)` : `P(H,${p},${nd.n === 0 ? "∞" : nd.n}) = (Φ^H)⁻¹ C(${p},${nd.n === 0 ? "∞" : nd.n})`;
  return `${head}, H = ${c.name} (${c.size} conjugate${c.size!==1?"s":""}${c.pres && c.pres.trim() ? ", " + c.pres : ""}); chromatic height ${nd.n === 0 ? "∞" : nd.n-1}`; }
function clickNode(nd){ if(sel.length === 2) sel = [nd]; else if(sel.includes(nd)) sel = sel.filter(x => x !== nd); else sel.push(nd); refresh(); }
function refresh(){
  allNodes.forEach(n => n.ring.setAttribute("display", "none")); sel.forEach(n => n.ring.setAttribute("display", "inline"));
  allArrows.forEach(A => A.el.classList.remove("sel"));
  allNodes.forEach(n => { if(n.rho) n.rho.el.classList.remove("sel"); });
  sel.forEach(n => { if(n.rho) n.rho.el.classList.add("sel"); });
  if(sel.length) spSel = null;
  let html = spSel ? spDescribe(spSel) : sel.length === 0 ? "Click a point of the spectrum; click a second one to compare (or a point of Spec A(G) to see its preimage under ρ)." : sel.map((n,i) => `<div>Q${i+1} = ${describe(n)}</div>`).join("");
  if(sel.length === 2){ const A = {k:sel[0].k, n:nOf(sel[0])}, B = {k:sel[1].k, n:nOf(sel[1])}, a = nm(A), b = nm(B);
    const r1 = incl(A,B), r2 = incl(B,A); let ans, refs;
    const refl = r => r.ref.length ? ` <span class="ref"></span>` : "";
    if(r1.st === "yes" && r2.st === "yes") ans = `<span class="yes">Same point</span> &ndash; Q1 = Q2.`;
    else if(r1.st === "yes") ans = `<span class="yes">Yes</span> &ndash; ${a} &sub; ${b}: ${r1.why}${refl(r1)} Hence Q1 lies in the closure of Q2.`;
    else if(r2.st === "yes") ans = `<span class="yes">Yes</span> &ndash; ${b} &sub; ${a}: ${r2.why}${refl(r2)} Hence Q2 lies in the closure of Q1.`;
    else if(r1.st === "open" || r2.st === "open"){ const o = r1.st === "open" ? [a,b,r1] : [b,a,r2];
      ans = `<span class="open">Undecided by the known theorems</span> &ndash; ${o[0]} &sub; ${o[1]}? ${o[2].why}${refl(o[2])}`; }
    else ans = `<span class="no">No</span> &ndash; neither contains the other.<br>${a} &sub; ${b}: ${r1.why}${refl(r1)}<br>${b} &sub; ${a}: ${r2.why}${refl(r2)}`;
    html += `<hr style="border:0;border-top:1px solid #e3e6ea;margin:6px 0"><div>${ans}</div>`;
    const ra = rhoName(A.k, A.n === Infinity ? 2 : A.n), rb = rhoName(B.k, B.n === Infinity ? 2 : B.n);
    const eq = (A.n === 1) === (B.n === 1) && (A.n === 1 ? A.k === B.k : opOf(A.k) === opOf(B.k));
    html += `<div style="margin-top:4px">&rho;(Q1) = ${ra}, &rho;(Q2) = ${rb}: ${eq ? "the same point of Spec A(G)" : "different points of Spec A(G)"}` +
      (eq && !(a === b) ? " (&rho; is not injective: it collapses P(H,p,n), n&gt;1, to p(H,p), and tower points of classes with conjugate O<sup>p</sup>)" : "") + ` <span class="ref">[BS17, comparison map]</span></div>`; }
  if(spSel) spSel.ring.setAttribute("display", "inline");
  document.getElementById("info").innerHTML = html; }
function spDescribe(nd){
  if(nd.key[0] === "g"){ const c = D.classes[nd.k];
    return `p(H,0) = ker φ<sub>H</sub>, H = ${c.name}: a minimal prime of A(G), one per conjugacy class (Dress). ρ<sup>-1</sup>(p(H,0)) = {P(H,*,1)}, the dense point of the tower of ${c.name}; p(H,0) ⊂ p(H,${p}).`; }
  const names = comps()[-1-nd.k].map(nameC);
  return `p(H,${p}) = {x ∈ A(G) : φ<sub>H</sub>(x) ∈ ${p}Z} for H ∈ {${names.join(", ")}} &ndash; these classes have conjugate O<sup>${p}</sup>(H) ~ ${nameC(opOf(comps()[-1-nd.k][0]))}, so they share one closed point <span class="ref">[Dress 1969]</span>. ρ<sup>-1</sup>(p(H,${p})) = all P(K,${p},n) with n &gt; 1 for these K (including n = &infin;).`; }

// ---------------------------------------------------------------- controls
function fit(np, nh){ const L = build(np, nh), r = rect();
  const x0 = -230, x1 = L.W + 40, y0 = Y_INF - 70, y1 = L.Ht + 20;
  const s = Math.min(r.width/(x1-x0), r.height/(y1-y0), 1.2); view.s = lastS = s;
  view.tx = -x0*s + (r.width-(x1-x0)*s)/2; view.ty = -y0*s + (r.height-(y1-y0)*s)/2; applyView(); }
function autoExtend(){ if(view.s >= lastS*0.62 || H >= D.maxh) return; lastS = view.s; build(p, H+2); }
function markPrime(){ document.querySelectorAll("#pquick button").forEach(b => b.classList.toggle("on", parseInt(b.dataset.p) === p)); }
function setPrime(q){ q = parseInt(q); if(!isPrime(q)) return; for(const k in noff) delete noff[k]; sel = []; spSel = null; fit(q, H); markPrime(); }
(function(){ const box = document.getElementById("pquick"); const list = PR.slice(0, 9);
  D.plist.forEach(q => { if(list.indexOf(q) < 0) list.push(q); }); list.sort((x,y) => x-y);
  list.forEach(q => { const b = document.createElement("button"); b.textContent = q; b.dataset.p = q; if(inG(q)){ b.className = "div"; b.title = q + " divides |G|"; } else b.title = q + " does not divide |G|";
    b.addEventListener("click", () => setPrime(q)); box.appendChild(b); }); })();
document.getElementById("zin").addEventListener("click", () => { const r = rect(); zoomAt(r.width/2, r.height/2, 1.3); });
document.getElementById("zout").addEventListener("click", () => { const r = rect(); zoomAt(r.width/2, r.height/2, 1/1.3); });
document.getElementById("fit").addEventListener("click", () => fit(p, D.h0));
document.getElementById("go").addEventListener("click", () => fit(p, parseInt(document.getElementById("nh").value) || D.h0));
document.getElementById("reset").addEventListener("click", () => { for(const k in noff) delete noff[k]; build(p, H); });
document.getElementById("clear").addEventListener("click", () => { sel = []; spSel = null; refresh(); });
document.getElementById("hideimp").addEventListener("change", e => svg.classList.toggle("hideimp", e.target.checked));
document.getElementById("allrho").addEventListener("change", e => svg.classList.toggle("allrho", e.target.checked));
window.addEventListener("message", e => { const q = e.data && e.data.p; if(q) setPrime(q); });
fit(D.p0, D.h0); markPrime();
})();
</script></body></html>
"""


def write_html(path, data, p0, h0, maxh=14):
    d = dict(data)
    d.update(p0=p0, h0=h0, maxh=maxh, colors=SL.class_palette(len(data["classes"])))
    html = (HTML.replace("__DATA__", json.dumps(d, ensure_ascii=False))
            .replace("__LABEL__", data["label"].replace("<", "&lt;").replace(">", "&gt;"))
            .replace("__P0__", str(p0)).replace("__H0__", str(h0)).replace("__MAXH__", str(maxh))
            .replace("__CX__", str(CX)).replace("__DYH__", str(DYH)).replace("__YINF__", str(Y_INF))
            .replace("__YTOP__", str(Y_TOP)).replace("__R__", str(R)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Interactive picture saved: {path}")


# =====================================================================

def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(
        description="p-local Balmer spectrum of the G-equivariant stable homotopy category of a finite group",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=SL.LIST_TEXT)
    ap.add_argument("group", nargs="?", help="name, e.g. S3, Z4, D4, Z2xZ2, A4")
    ap.add_argument("--pres", help='presentation, e.g. "a,b | a^4, b^2, (ab)^2"')
    ap.add_argument("--gens", help='permutation generators, e.g. "(0 1 2),(0 1)"')
    ap.add_argument("--list", action="store_true", help="show well-known groups")
    ap.add_argument("--prime", type=int, help="the prime p (if omitted it is asked for)")
    ap.add_argument("--out", default="equivariant_spectrum_local.png")
    ap.add_argument("--html", help="interactive HTML (default: same as --out, extension .html)")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--no-pres", action="store_true", help="skip presentations of the subgroups (faster)")
    ap.add_argument("--heights", type=int, default=3, help="number of chromatic heights shown (default 3)")
    ap.add_argument("--max-cosets", type=int, default=200000)
    a = ap.parse_args()
    if a.list:
        print(SL.LIST_TEXT)
        return
    if a.pres:
        n, gens, names = SL.group_from_presentation(a.pres, a.max_cosets)
        spec = SL.Spec(n, gens, names)
        label = "<" + a.pres.strip().strip("<>") + ">"
    elif a.gens:
        spec = SL.parse_perm_gens(a.gens)
        label = f"<{a.gens}>"
    elif a.group:
        spec = SL.named_group(a.group)
        label = a.group.upper()
    else:
        ap.error("give a group name, --pres or --gens (or --list)")
    print(f"Group {label}\nConjugacy classes of subgroups (= towers of the p-local spectrum):")
    data = ES.prepare(spec, label, want_pres=not a.no_pres)
    print(f"\n|G| = {data['G']}, {len(data['classes'])} conjugacy classes; primes dividing |G|: {data['plist']}")
    p = a.prime
    while p is None:
        try:
            s = input(f"Choose a prime p (primes dividing |G|: {data['plist']}; any prime is allowed): ").strip()
        except EOFError:
            p = data["plist"][0] if data["plist"] else 2
            print(f"(no input; using p = {p})")
            break
        if s.isdigit() and is_prime(int(s)):
            p = int(s)
        else:
            print("  not a prime, try again.")
    if not is_prime(p):
        sys.exit(f"{p} is not a prime.")
    comps, op = components(data, p)
    names = [c["name"] for c in data["classes"]]
    print(f"\n{p}-local spectrum: {len(data['classes'])} towers, {len(comps)} connected component(s) "
          f"(classes with the same O^{p}(H) up to conjugacy):")
    for ks in comps:
        print("  O^%d ~ %s:  " % (p, names[op[ks[0]]]) + ", ".join(f"[{k}] {names[k]}" for k in ks))
    print(f"Inclusions P(K,{p},n+d) <= P(H,{p},n) between different towers:")
    cnt = 0
    for e in data["edges"]:
        if e["p"] == p:
            d = str(e["hi"]) if e["lo"] == e["hi"] else f"{e['lo']}..{e['hi']} (only upper bound {e['hi']} guaranteed)"
            print(f"  [{e['k']}] {names[e['k']]} -> [{e['l']}] {names[e['l']]}   d = {d}" + ("   (implied by the others)" if e["red"] else ""))
            cnt += 1
    if not cnt:
        print("  none (every O^p(H) = H up to conjugacy: the towers are pairwise unrelated)")
    H = max(1, a.heights)
    if not a.no_png:
        draw_png(a.out, data, p, H)
    if not a.no_html:
        write_html(a.html or re.sub(r"\.png$", "", a.out) + ".html", data, p, H)


if __name__ == "__main__":
    main()
