"""Render the fitted photocentre orbit. ImageMagick is only needed to rebuild PNGs."""
from math import sin, cos, radians, tau, sqrt
import subprocess
import os

def coefficients(axis, row):
    i,w,n = (radians(float(row[k])) for k in ("inclination","arg_periastron","pos_ascending_node"))
    return (axis*(cos(n)*cos(w)-sin(n)*sin(w)*cos(i)),
            axis*(sin(n)*cos(w)+cos(n)*sin(w)*cos(i)),
            axis*(-cos(n)*sin(w)-sin(n)*cos(w)*cos(i)),
            axis*(-sin(n)*sin(w)+cos(n)*cos(w)*cos(i)))

def render(path, ecc, coeff):
    a,b,f,g = coeff
    points = []
    for step in range(361):
        anomaly = tau * step/360
        x,y = cos(anomaly)-ecc, sqrt(1-ecc**2)*sin(anomaly)
        points.append((b*x+g*y,a*x+f*y))
    span = max(abs(v) for p in points for v in p)
    scale = 144/span
    xy = " ".join(f"{200+east*scale:.3f},{190-north*scale:.3f}" for east,north in points)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400">
    <rect width="400" height="400" fill="white"/>
    <path d="M40 190H360 M200 35V345" stroke="#b3c1cc"/>
    <polyline points="{xy}" fill="none" stroke="#186c86" stroke-width="3"/>
    <circle cx="200" cy="190" r="3" fill="#283a48"/>
    <g fill="#283a48" font-size="14" text-anchor="middle">
    <text x="200" y="22">North</text><text x="378" y="195">East</text>
    <text x="200" y="368">Fitted photocentre orbit</text>
    <text x="200" y="389">Full axis width = {320/scale:.3g} mas</text></g></svg>"""
    path.parent.mkdir(exist_ok=True)
    subprocess.run(["magick","-font",os.environ.get("PLOT_FONT","/System/Library/Fonts/Supplemental/Arial.ttf"),"svg:-","-strip",str(path)],input=svg,text=True,check=True)
