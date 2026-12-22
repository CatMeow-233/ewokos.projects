"""pyexpat / xml.etree - the vendored expat (with 3.12's xcs.c)."""
import io
import unittest
import xml.etree.ElementTree as ET

DOC = """<?xml version="1.0" encoding="utf-8"?>
<root attr="v">
  <item id="1">alpha</item>
  <item id="2">beta</item>
  <empty/>
</root>"""


class TestElementTree(unittest.TestCase):
    def test_fromstring(self):
        root = ET.fromstring(DOC)
        self.assertEqual(root.tag, "root")
        self.assertEqual(root.get("attr"), "v")
        items = root.findall("item")
        self.assertEqual([i.text for i in items], ["alpha", "beta"])
        self.assertEqual([i.get("id") for i in items], ["1", "2"])

    def test_tostring_roundtrip(self):
        root = ET.fromstring(DOC)
        out = ET.tostring(root, encoding="unicode")
        again = ET.fromstring(out)
        self.assertEqual([i.text for i in again.findall("item")],
                         ["alpha", "beta"])

    def test_parse_fileobj(self):
        tree = ET.parse(io.StringIO(DOC))
        self.assertEqual(tree.getroot().tag, "root")

    def test_iterparse(self):
        events = [tag for _, elem in ET.iterparse(io.StringIO(DOC))
                  for tag in [elem.tag]]
        self.assertIn("item", events)
        self.assertIn("root", events)

    def test_build_tree(self):
        root = ET.Element("a", {"k": "v"})
        ET.SubElement(root, "b").text = "中文"
        out = ET.tostring(root, encoding="unicode")
        self.assertIn("中文", out)
        self.assertEqual(ET.fromstring(out)[0].text, "中文")

    def test_syntax_error(self):
        with self.assertRaises(ET.ParseError):
            ET.fromstring("<a><b></a>")


if __name__ == "__main__":
    unittest.main()