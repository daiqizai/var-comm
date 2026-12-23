"""Translate the Figure 1 scene into editable PowerPoint and diagrams.net objects."""
from __future__ import annotations

from base64 import b64encode
from html import escape
from itertools import groupby
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote
import xml.etree.ElementTree as ET
import zlib

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Pt


def label_runs(text):
    """Keep indices, pilot/payload superscripts and exponents editable."""
    for part in re.split(r"([_^]\{[^{}]+\})", text):
        if part:
            if part.startswith(("_{", "^{")):
                yield part[2:-1], "sub" if part[0] == "_" else "sup"
            else:
                yield part, None


def groups(scene):
    """Keep paint order, grouping adjacent objects of the same component."""
    for name, items in groupby(scene["items"], key=lambda i: i.get("group")):
        yield name, list(items)


def bounds(item):
    if "points" in item:
        xs, ys = zip(*item["points"])
        return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
    return item["x"], item["y"], item["w"], item["h"]


def group_bounds(items):
    boxes = []
    for i in items:
        x, y, w, h = bounds(i)
        if i.get("angle", 0) % 180 == 90:
            x, y, w, h = x + (w - h) / 2, y + (h - w) / 2, h, w
        boxes.append((x, y, x + w, y + h))
    left, top, right, bottom = zip(*boxes)
    return min(left), min(top), max(right) - min(left), max(bottom) - min(top)


def ppt_line(shapes, item, unit):
    points = [(unit(x), unit(y)) for x, y in item["points"]]
    if len(points) == 2:
        return shapes.add_connector(MSO_CONNECTOR.STRAIGHT, *points[0], *points[1])

    # Preserve the whole wire (or signal trace) as one connector with editable
    # vertices. The standard elbow presets can silently reroute a bend.
    xs, ys = zip(*points)
    x, y = min(xs), min(ys)
    wire = shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x, y, max(xs), max(ys))
    props = wire._element.spPr
    geom = OxmlElement("a:custGeom")
    props.replace(props.find(qn("a:prstGeom")), geom)
    paths = OxmlElement("a:pathLst")
    geom.append(paths)
    path = OxmlElement("a:path")
    path.attrib.update({"w": str(max(1, wire.width)), "h": str(max(1, wire.height)), "fill": "none"})
    paths.append(path)
    for n, (px, py) in enumerate(points):
        op = OxmlElement("a:lnTo" if n else "a:moveTo")
        pt = OxmlElement("a:pt")
        pt.attrib.update({"x": str(px - x), "y": str(py - y)})
        op.append(pt)
        path.append(op)
    return wire


def ppt_shape(shapes, item, assets, unit):
    kind = item["kind"]
    if kind == "line":
        shape = ppt_line(shapes, item, unit)
    elif kind == "poly":
        points = [(unit(x), unit(y)) for x, y in item["points"]]
        path = shapes.build_freeform(*points[0])
        shape = path.add_line_segments(points[1:], close=True).convert_to_shape()
    else:
        box = [unit(v) for v in bounds(item)]
        if kind == "image":
            return shapes.add_picture(str(assets / item["file"]), *box)
        if kind == "text":
            shape = shapes.add_textbox(*box)
            shape.rotation = item.get("angle", 0)
            tf = shape.text_frame
            tf.auto_size, tf.word_wrap = MSO_AUTO_SIZE.NONE, False
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            p = tf.paragraphs[0]
            p.alignment = getattr(PP_ALIGN, item.get("align", "center").upper())
            p.space_before = p.space_after = Pt(0)
            for part, script in label_runs(item["text"]):
                run = p.add_run()
                run.text = part
                run.font.name, run.font.size = "Arial", unit(item["size"])
                run.font.bold = item.get("bold", False)
                run.font.color.rgb = RGBColor.from_string(item["color"])
                if script:
                    run._r.get_or_add_rPr().set("baseline", "-25000" if script == "sub" else "30000")
            shape.name = p.text
            return shape
        radius = item.get("radius", 0)
        preset = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
        shape = shapes.add_shape(MSO_SHAPE.OVAL if kind == "ellipse" else preset, *box)
        if radius and kind == "rect":
            shape.adjustments[0] = min(0.5, radius / min(item["w"], item["h"]))

    if kind != "line":
        if item.get("end"):
            shape.fill.gradient()
            shape.fill.gradient_angle = 0 if item.get("horizontal") else 270
            for stop, key in zip(shape.fill.gradient_stops, ("fill", "end")):
                stop.color.rgb = RGBColor.from_string(item[key])
                if "opacity" in item:
                    alpha = OxmlElement("a:alpha")
                    alpha.set("val", str(round(100000*item["opacity"])))
                    stop._gs.find(qn("a:srgbClr")).append(alpha)
        elif item.get("fill"):
            shape.fill.solid()
            shape.fill.fore_color.rgb = RGBColor.from_string(item["fill"])
        else:
            shape.fill.background()
    if item.get("stroke"):
        shape.line.color.rgb = RGBColor.from_string(item["stroke"])
        shape.line.width = unit(item.get("lw", 1))
        if item.get("dash"):
            shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        line = shape._element.spPr.ln
        line.append(OxmlElement("a:round"))
        if item.get("arrow"):
            head = OxmlElement("a:tailEnd")
            head.attrib.update({"type": "triangle", "w": "med", "len": "lg"})
            line.append(head)
    else:
        shape.line.fill.background()

    shape.shadow.inherit = False  # suppress Office theme effects
    if item.get("shadow"):
        shadow = OxmlElement("a:outerShdw")
        shadow.attrib.update({"dir": "5400000", "dist": str(unit(1.6)), "blurRad": str(unit(4))})
        color = OxmlElement("a:srgbClr")
        color.set("val", "213954")
        alpha = OxmlElement("a:alpha")
        alpha.set("val", "15000")
        color.append(alpha)
        shadow.append(color)
        shape._element.spPr.effectLst.append(shadow)
    return shape


def powerpoint(scene, output):
    deck = Presentation()
    scale = Pt(960) / scene["width"]

    def unit(v):
        return Emu(round(v * scale))

    deck.slide_width, deck.slide_height = unit(scene["width"]), unit(scene["height"])
    shapes = deck.slides.add_slide(deck.slide_layouts[6]).shapes
    assets = Path(scene["assets"])
    for name, items in groups(scene):
        # Cache the next object ID for dense grids, then release it before
        # add_group_shape allocates a fresh ID through the underlying XML tree.
        shapes.turbo_add_enabled = len(items) > 32
        members = [ppt_shape(shapes, i, assets, unit) for i in items]
        shapes.turbo_add_enabled = False
        if name:
            group = shapes.add_group_shape(members) if len(members) > 1 else members[0]
            group.name = name
            if len(members) > 1 and any(i.get("angle") for i in items):
                # python-pptx measures unrotated text boxes. Correct the native
                # selection bounds while keeping the child transform at 1:1.
                x, y, w, h = map(unit, group_bounds(items))
                g = group._element
                g.x = g.chOff.x = x
                g.y = g.chOff.y = y
                g.cx = g.chExt.cx = w
                g.cy = g.chExt.cy = h
    deck.save(output)


def num(value):
    return f"{value:.4f}".rstrip("0").rstrip(".")


def stencil(item):
    """Native diagrams.net stencil encoded as URI-escaped XML and raw DEFLATE."""
    x, y, w, h = bounds(item)
    shape = ET.Element("shape", name="Polygon", w=num(w), h=num(h), aspect="variable",
                       strokewidth="inherit")
    path = ET.SubElement(ET.SubElement(shape, "background"), "path")
    for n, (px, py) in enumerate(item["points"]):
        ET.SubElement(path, "line" if n else "move", x=num(px - x), y=num(py - y))
    ET.SubElement(path, "close")
    ET.SubElement(ET.SubElement(shape, "foreground"), "fillstroke")
    data = quote(ET.tostring(shape, encoding="unicode"), safe="").encode()
    compressor = zlib.compressobj(wbits=-15)
    return b64encode(compressor.compress(data) + compressor.flush()).decode()


def drawio_style(i, assets):
    kind = i["kind"]
    if kind == "image":
        png = b64encode((assets / i["file"]).read_bytes()).decode()
        return f"shape=image;imageAspect=0;image=data:image/png,{png};"
    if kind == "text":
        return ("text;html=1;strokeColor=none;fillColor=none;verticalAlign=middle;spacing=0;"
                f"align={i.get('align', 'center')};rotation={i.get('angle', 0)};fontFamily=Arial;"
                f"fontSize={i['size']};fontStyle={int(i.get('bold', False))};fontColor=#{i['color']};")
    if kind == "poly":
        style = f"shape=stencil({stencil(i)});"
    elif kind == "line":
        style = "edgeStyle=none;startArrow=none;"
        style += "endArrow=block;endFill=1;" if i.get("arrow") else "endArrow=none;"
    elif kind == "ellipse":
        style = "ellipse;"
    elif i.get("radius"):
        style = f"rounded=1;absoluteArcSize=1;arcSize={num(2 * i['radius'])};"
    else:
        style = "rounded=0;"
    for key in ("stroke", "fill"):
        color = "#" + i[key] if i.get(key) else "none"
        style += f"{key}Color={color};"
    if i.get("end"):
        direction = "east" if i.get("horizontal") else "south"
        style += f"gradientColor=#{i['end']};gradientDirection={direction};"
    if "opacity" in i:
        style += f"opacity={round(100*i['opacity'])};"
    return (style + f"strokeWidth={i.get('lw', 1)};dashed={int(i.get('dash', False))};"
            f"shadow={int(i.get('shadow', False))};")


def drawio(scene, output):
    doc = ET.Element("mxfile", host="app.diagrams.net", type="device")
    diagram = ET.SubElement(doc, "diagram", name="Dual-domain image JSCC", id="figA0")
    model = ET.SubElement(diagram, "mxGraphModel", page="1", pageScale="1", grid="0",
                          pageWidth=num(scene["width"]), pageHeight=num(scene["height"]))
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")

    def vertex(cell, box, ox=0, oy=0):
        cell.set("vertex", "1")
        x, y, w, h = box
        ET.SubElement(cell, "mxGeometry", x=num(x - ox), y=num(y - oy), width=num(w),
                      height=num(h), attrib={"as": "geometry"})

    def edge(cell, points, ox, oy):
        cell.set("edge", "1")
        geom = ET.SubElement(cell, "mxGeometry", relative="1", attrib={"as": "geometry"})
        for key, (x, y) in (("sourcePoint", points[0]), ("targetPoint", points[-1])):
            ET.SubElement(geom, "mxPoint", x=num(x - ox), y=num(y - oy), attrib={"as": key})
        if len(points) > 2:
            mids = ET.SubElement(geom, "Array", {"as": "points"})
            for x, y in points[1:-1]:
                ET.SubElement(mids, "mxPoint", x=num(x - ox), y=num(y - oy))

    assets = Path(scene["assets"])
    for name, items in groups(scene):
        parent, ox, oy = "1", 0, 0
        if name and len(items) > 1:
            parent = str(len(root))
            group = ET.SubElement(root, "mxCell", id=parent, parent="1", style="group;",
                                  name=name, connectable="0")
            box = group_bounds(items)
            vertex(group, box)
            ox, oy = box[:2]
        for i in items:
            label = "".join(f"<{tag}>{escape(s)}</{tag}>" if tag else escape(s)
                            for s, tag in label_runs(i.get("text", "")))
            cell = ET.SubElement(root, "mxCell", id=str(len(root)), parent=parent,
                                 style=drawio_style(i, assets), value=label)
            if i["kind"] == "line":
                edge(cell, i["points"], ox, oy)
            else:
                vertex(cell, bounds(i), ox, oy)

    ET.indent(doc)
    ET.ElementTree(doc).write(output, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    scene_path, pptx_path, drawio_path = map(Path, sys.argv[1:])
    data = json.loads(scene_path.read_text(encoding="utf-8"))
    powerpoint(data, pptx_path)
    drawio(data, drawio_path)
