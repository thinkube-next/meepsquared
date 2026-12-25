# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate the package artwork with fontTools and a thinkube-style checkout.

Run python assets/build_brand.py /path/to/thinkube-style after installing
thinkube-style's development dependencies. The generated SVGs need no fonts.
"""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)


def build(style):
    icons = style / "public/icons"
    mark = ET.parse(icons / "tk_logo.svg").getroot()
    mark[0].text = "thinkube Meep²"
    mark[1].set("class", "mark")
    ET.SubElement(mark, f"{{{NS}}}style").text = "@media(prefers-color-scheme:dark){.mark{fill:#edf4f1}}"
    ET.ElementTree(mark).write(HERE / "meepsquared.svg", encoding="unicode")

    # Use the same Poppins Medium baseline and scale as the trainer descriptor.
    logo = ET.parse(icons / "tk_full_logo.svg").getroot()
    logo[0].text = "thinkube Meep²"
    # Allow for the descender of the p.
    logo.set("viewBox", "116 212 1924 540")
    descriptor = ET.SubElement(logo[1], f"{{{NS}}}g", transform="translate(618 695) scale(.17 -.17)")
    with TTFont(style / "node_modules/@fontsource/poppins/files/poppins-latin-500-normal.woff") as font:
        glyphs = font.getGlyphSet()
        x = 0
        for char in "Meep²":
            glyph = glyphs[font.getBestCmap()[ord(char)]]
            pen = SVGPathPen(glyphs)
            glyph.draw(pen)
            ET.SubElement(descriptor, f"{{{NS}}}path", transform=f"translate({x} 0)", d=pen.getCommands())
            x += glyph.width
    for theme, ink in (("light", "#102f35"), ("dark", "#edf4f1")):
        logo[1].set("fill", ink)
        ET.ElementTree(logo).write(HERE / f"meepsquared-logo-{theme}.svg", encoding="unicode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("style", type=Path)
    build(parser.parse_args().style)
