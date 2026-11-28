"""A STEP file as the kernel's own reader hands it over: one entry per placement.

build123d's ``import_step`` gives every placement the name and the colour of the
product it places, so three placements of one product read back alike whatever
the file says of each. The kernel's reader keeps the two apart, as the CAD
programs built on it do: a label per placement, holding the name and the colour
written for that placement, which refers to a label for the product with its
own. Those are what is read here.
"""

from __future__ import annotations

import re
from pathlib import Path

#: The length one unit of the document read into stands for, in metres: mm.
_METRES_PER_UNIT = 0.001

#: The entities a solid's geometry is written as: with no cavity, and with one.
_SOLID = re.compile(r"=\s*(?:MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS)\s*\(")


def step_solid_definitions(path: str | Path) -> int:
    """How many solids the file holds the geometry of, however often each is placed."""
    return len(_SOLID.findall(Path(path).read_bytes().decode("utf-8")))


def step_occurrences(path: str | Path) -> list[dict]:
    """Every placement of a shape that is not an assembly, in no promised order.

    ``name`` and ``colour`` are the placement's own; ``product`` and
    ``product_colour`` are those of the shape it places, and ``definition`` tells
    that shape from every other in the file. ``above`` holds the product names of
    the assemblies over it, root first, and ``shape`` is the kernel's shape where
    the file places it. A colour is ``(r, g, b, a)`` rounded to four places, or
    ``None`` where the file gives none.
    """
    from OCP.gp import gp_Trsf
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.Quantity import Quantity_ColorRGBA
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label, TDF_LabelSequence, TDF_Tool
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import (
        XCAFDoc_ColorTool,
        XCAFDoc_ColorType,
        XCAFDoc_DocumentTool,
        XCAFDoc_ShapeTool,
    )

    # Initialised and never opened by the application, which would keep it for
    # as long as the process lives.
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    XCAFDoc_DocumentTool.SetLengthUnit_s(doc, _METRES_PER_UNIT)
    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    reader.SetNameMode(True)
    read = reader.ReadFile(str(path)) == IFSelect_ReturnStatus.IFSelect_RetDone
    if not read or not reader.Transfer(doc):
        raise ValueError(f"{path}: the kernel could not read it as STEP")
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name(label) -> str | None:
        held = TDataStd_Name()
        if label.FindAttribute(TDataStd_Name.GetID_s(), held):
            return held.Get().ToExtString()
        return None

    def colour(label) -> tuple | None:
        for kind in (
            XCAFDoc_ColorType.XCAFDoc_ColorSurf,
            XCAFDoc_ColorType.XCAFDoc_ColorGen,
            XCAFDoc_ColorType.XCAFDoc_ColorCurv,
        ):
            held = Quantity_ColorRGBA()
            if XCAFDoc_ColorTool.GetColor_s(label, kind, held):
                rgb = held.GetRGB()
                return tuple(
                    round(v, 4) for v in (rgb.Red(), rgb.Green(), rgb.Blue(), held.Alpha())
                )
        return None

    def entry(label) -> str:
        text = TCollection_AsciiString()
        TDF_Tool.Entry_s(label, text)
        return text.ToCString()

    found: list[dict] = []

    def walk(label, parent, above: tuple) -> None:
        placed = label
        if XCAFDoc_ShapeTool.IsReference_s(label):
            placed = TDF_Label()
            XCAFDoc_ShapeTool.GetReferredShape_s(label, placed)
        world = parent.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(label).Transformation())
        if XCAFDoc_ShapeTool.IsAssembly_s(placed):
            components = TDF_LabelSequence()
            XCAFDoc_ShapeTool.GetComponents_s(placed, components, False)
            for place in range(1, components.Length() + 1):
                walk(components.Value(place), world, (*above, name(placed)))
            return
        found.append(
            {
                "name": name(label),
                "colour": colour(label),
                "product": name(placed),
                "product_colour": colour(placed),
                "definition": entry(placed),
                "above": above,
                "shape": XCAFDoc_ShapeTool.GetShape_s(placed).Moved(TopLoc_Location(world)),
            }
        )

    free = TDF_LabelSequence()
    shape_tool.GetFreeShapes(free)
    for place in range(1, free.Length() + 1):
        walk(free.Value(place), gp_Trsf(), ())
    return found
