# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate the package artwork with fontTools and a thinkube-style checkout.

Run python assets/build_brand.py /path/to/thinkube-style after installing
thinkube-style's development dependencies. The generated SVGs need no fonts.
"""
import argparse
from pathlib import Path

from fontTools.pens.transformPen import TransformPen

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent

def build(style):
    with TTFont(style / "node_modules/@fontsource/poppins/files/poppins-latin-600-normal.woff") as font:
        glyphs = font.getGlyphSet()
        cmap = font.getBestCmap()

        def outline(text, x, baseline, scale):
            pen = SVGPathPen(glyphs, ntos=lambda n: f"{round(n, 2):g}")
            for char in text:
                glyph = glyphs[cmap[ord(char)]]
                glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x, baseline)))
                x += glyph.width * scale
            return pen.getCommands()

        # Enlarge the superscript for the standalone icon at tab sizes.
        icon = outline("m", -17, 364, .319) + outline("²", 266, 337, .46)
        name = outline("Meep²", -40, 500, .69)

    def svg(viewbox, ink, content, css=""):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}" role="img">'
                f'<title>Meep²</title>{css}<g fill="{ink}" fill-rule="evenodd">'
                f'<path d="{content}"/></g></svg>\n')

    css = "<style>@media(prefers-color-scheme:dark){g{fill:#edf4f1}}</style>"
    (HERE / "meepsquared.svg").write_text(svg("0 0 421 372", "#102f35", icon, css))
    for theme, ink in (("light", "#102f35"), ("dark", "#edf4f1")):
        logo = svg("0 0 2139 690", ink, name)
        (HERE / f"meepsquared-logo-{theme}.svg").write_text(logo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("style", type=Path)
    build(parser.parse_args().style)
