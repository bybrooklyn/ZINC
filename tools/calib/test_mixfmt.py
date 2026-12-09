"""mixfmt renders the gate text's tool conversation byte for byte (run: python3 tools/calib/test_mixfmt.py)."""
import json, os, re, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mixfmt import SYS, call_xml, conv, preamble

GATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools/gate/tools.txt")


class T(unittest.TestCase):
    def test_gate_tool_conversation(self):
        g = open(GATE, encoding="utf8").read()
        # the gate has a second system message after the tools; the jinja template has one
        second = g.index("<|im_start|>system\n", 5)
        user = g.index("<|im_start|>user\n")
        want = (g[:second] + g[user:]).rstrip("\n")
        tools = [json.loads(ln)["function"] for ln in g[g.index("<tools>\n") + 8:g.index("\n</tools>")].split("\n")]
        end = want.index("<|im_start|>assistant\n<think>\nTwo functions")
        # first exchange: user, assistant (think + text + grep call), tool reply
        asst = re.search(r"<think>\n(.*?)\n</think>(.*?)<tool_call>\n<function=grep>", want, re.S)
        turns = [("user", "The invoice totals are off by a cent sometimes. Can you find out why and fix it?", "", ""),
                 ("assistant", asst.group(2), asst.group(1), call_xml("grep", {"pattern": "def (total|subtotal)", "path": "billing/"})),
                 ("tool", "billing/invoice.py:41:    def subtotal(self):\nbilling/invoice.py:47:    def total(self):", "", "")]
        self.assertEqual(conv(preamble(SYS, tools), turns), want[:end].rstrip("\n"))

    def test_earlier_turns_get_an_empty_think(self):
        s = conv("S", [("user", "a", "", ""), ("assistant", "b", "why", ""), ("user", "c", "", ""), ("assistant", "d", "why", "")])
        self.assertIn("<|im_start|>assistant\n<think></think>b<|im_end|>", s)
        self.assertTrue(s.endswith("<|im_start|>assistant\n<think>\nwhy\n</think>d<|im_end|>"))

    def test_call_xml_values(self):
        self.assertEqual(call_xml("f", {"a": "x", "n": 3, "l": [1, 2]}),
                         "<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n<parameter=n>\n3\n</parameter>\n"
                         "<parameter=l>\n[1, 2]\n</parameter>\n</function>\n</tool_call>")


if __name__ == "__main__":
    unittest.main()
