"""Append the Artifact Tool-authored tab, preserving original worksheet XML."""

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
def tag(name):
    return f"{{{NS}}}{name}"
def encoded(root):
    ET.register_namespace("", root.tag[1:].split("}")[0])
    ET.register_namespace("r", REL)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)

path = Path("DAC_AES Exps.xlsx")
backup = Path("tmp/custom_v1/baseline_workbook.xlsx")
if not backup.exists():
    backup.write_bytes(path.read_bytes())
with ZipFile(backup) as z:
    parts = {name: z.read(name) for name in z.namelist()}
with ZipFile("tmp/custom_v1/new_tab.xlsx") as z:
    new = {name: z.read(name) for name in z.namelist()}
styles, added_styles = ET.fromstring(parts["xl/styles.xml"]), ET.fromstring(new["xl/styles.xml"])
offsets = {}
for section in ("fonts", "fills", "borders"):
    dest, src = styles.find(tag(section)), added_styles.find(tag(section))
    offsets[section] = len(dest)
    dest.extend(deepcopy(list(src)))
    dest.set("count", str(len(dest)))
num_map = {}
src_num = added_styles.find(tag("numFmts"))
if src_num is not None:
    dest_num = styles.find(tag("numFmts"))
    if dest_num is None:
        dest_num = ET.Element(tag("numFmts"), count="0")
        styles.insert(0, dest_num)
    next_id = max([163] + [int(f.attrib["numFmtId"]) for f in dest_num]) + 1
    for fmt in src_num:
        copied = deepcopy(fmt)
        num_map[int(fmt.attrib["numFmtId"])] = next_id
        copied.set("numFmtId", str(next_id))
        next_id += 1
        dest_num.append(copied)
    dest_num.set("count", str(len(dest_num)))
dest_xf = styles.find(tag("cellXfs"))
style_offset = len(dest_xf)
for xf in added_styles.find(tag("cellXfs")):
    xf = deepcopy(xf)
    for field, section in (("fontId", "fonts"), ("fillId", "fills"), ("borderId", "borders")):
        xf.set(field, str(int(xf.get(field, "0")) + offsets[section]))
    number = int(xf.get("numFmtId", "0"))
    if number in num_map:
        xf.set("numFmtId", str(num_map[number]))
    xf.set("xfId", "0")
    dest_xf.append(xf)
dest_xf.set("count", str(len(dest_xf)))
parts["xl/styles.xml"] = encoded(styles)

sheet = ET.fromstring(new["xl/worksheets/sheet1.xml"])
if "xl/sharedStrings.xml" in new:
    added_strings = ET.fromstring(new["xl/sharedStrings.xml"])
    strings = ET.fromstring(parts["xl/sharedStrings.xml"]) if "xl/sharedStrings.xml" in parts else ET.Element(tag("sst"))
    string_offset = len(strings)
    strings.extend(deepcopy(list(added_strings)))
    strings.set("uniqueCount", str(len(strings)))
    strings.set("count", str(int(strings.get("count", "0")) + int(added_strings.get("count", str(len(added_strings))))))
    parts["xl/sharedStrings.xml"] = encoded(strings)
    for cell in sheet.iter(tag("c")):
        if cell.get("t") == "s":
            v = cell.find(tag("v"))
            v.text = str(int(v.text) + string_offset)
for element in sheet.iter():
    attr = "style" if element.tag == tag("col") else "s"
    if attr in element.attrib:
        element.set(attr, str(int(element.attrib[attr]) + style_offset))
parts["xl/worksheets/sheet2.xml"] = encoded(sheet)

book = ET.fromstring(parts["xl/workbook.xml"])
sheets = book.find(tag("sheets"))
assert len(sheets) == 1 and sheets[0].attrib["name"] == "Sheet1"
rels = ET.fromstring(parts["xl/_rels/workbook.xml.rels"])
rid = "rId" + str(max(int(r.attrib["Id"][3:]) for r in rels) + 1)
ET.SubElement(sheets, tag("sheet"), {"name": "Maze custom v1", "sheetId": "2", f"{{{REL}}}id": rid})
ET.SubElement(rels, f"{{{PKG}}}Relationship", {"Id": rid, "Type": REL + "/worksheet", "Target": "worksheets/sheet2.xml"})
calc = book.find(tag("calcPr"))
if calc is None:
    calc = ET.SubElement(book, tag("calcPr"))
calc.attrib.update(calcMode="autoNoTable", iterate="1", iterateCount="100", iterateDelta="0.001")
parts["xl/workbook.xml"] = encoded(book)
parts["xl/_rels/workbook.xml.rels"] = encoded(rels)
types = ET.fromstring(parts["[Content_Types].xml"])
ET.SubElement(types, f"{{{CT}}}Override", {"PartName": "/xl/worksheets/sheet2.xml",
              "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"})
if not any(t.get("PartName") == "/xl/sharedStrings.xml" for t in types) and "xl/sharedStrings.xml" in parts:
    ET.SubElement(types, f"{{{CT}}}Override", {"PartName": "/xl/sharedStrings.xml",
                  "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"})
parts["[Content_Types].xml"] = encoded(types)
result = Path("tmp/custom_v1/updated_workbook.xlsx")
with ZipFile(result, "w", ZIP_DEFLATED) as z:
    for name, data in parts.items():
        z.writestr(name, data)
with ZipFile(backup) as before, ZipFile(result) as after:
    assert before.read("xl/worksheets/sheet1.xml") == after.read("xl/worksheets/sheet1.xml")
result.replace(path)
print("Appended Maze custom v1; baseline worksheet XML preserved exactly")
