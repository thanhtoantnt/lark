"""Property-based tests for lark using Hypothesis."""
import unittest
from hypothesis import given, settings, example, strategies as st

from lark.lexer import LineCounter, PatternStr, PatternRE, TerminalDef, Token
from lark.tree import Tree
from lark.utils import get_regexp_width


# --- Strategies ---

token_types = st.text(alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="_"), min_size=1, max_size=20)
token_values = st.text(max_size=100)

def tokens():
    return st.builds(
        Token._future_new,
        type=token_types,
        value=token_values,
        start_pos=st.none() | st.integers(0, 10000),
        line=st.none() | st.integers(1, 1000),
        column=st.none() | st.integers(1, 1000),
        end_line=st.none() | st.integers(1, 1000),
        end_column=st.none() | st.integers(1, 1000),
        end_pos=st.none() | st.integers(0, 10000),
    )

def trees(max_depth=3):
    return st.recursive(
        st.builds(Tree, data=st.text(min_size=1, max_size=10), children=st.just([])),
        lambda children: st.builds(Tree, data=st.text(min_size=1, max_size=10), children=st.lists(children, max_size=4)),
        max_leaves=max_depth,
    )

simple_regexes = st.sampled_from([r"a", r"[a-z]", r"\d+", r"[a-zA-Z_]\w*", r"\s+", r".", r"a{2,5}", r"(a|b)"])


# --- TerminalDef roundtrip ---

class TestTerminalDefSerialize(unittest.TestCase):

    @given(
        name=token_types,
        value=st.text(min_size=1, max_size=50),
        priority=st.integers(-10, 10),
    )
    @example(name="A", value="hello", priority=0)
    @example(name="X", value="", priority=-1)
    @settings(max_examples=100)
    def test_patternstr_terminaldef_roundtrip(self, name, value, priority):
        """TerminalDef with PatternStr serializes and deserializes with same name/value/priority.

        NOTE: Pattern.__eq__ compares flags as frozenset, but deserialize produces a list,
        so td2.pattern == td.pattern is always False — known bug in Pattern._deserialize.
        We assert the meaningful fields directly instead.
        """
        td = TerminalDef(name, PatternStr(value), priority)
        data = td.serialize()
        td2 = TerminalDef.deserialize(data, {})
        assert td2.name == td.name
        assert type(td2.pattern) is PatternStr
        assert td2.pattern.value == td.pattern.value
        assert frozenset(td2.pattern.flags) == td.pattern.flags
        assert td2.priority == td.priority

    @given(
        name=token_types,
        value=simple_regexes,
        priority=st.integers(-10, 10),
    )
    @settings(max_examples=50)
    def test_patternre_terminaldef_roundtrip(self, name, value, priority):
        """TerminalDef with PatternRE serializes and deserializes with same name/value/priority.

        See note in test_patternstr_terminaldef_roundtrip re: Pattern.__eq__ bug.
        """
        td = TerminalDef(name, PatternRE(value), priority)
        data = td.serialize()
        td2 = TerminalDef.deserialize(data, {})
        assert td2.name == td.name
        assert type(td2.pattern) is PatternRE
        assert td2.pattern.value == td.pattern.value
        assert frozenset(td2.pattern.flags) == td.pattern.flags
        assert td2.priority == td.priority


# --- Token.update ---

class TestTokenUpdate(unittest.TestCase):

    @given(tok=tokens())
    @settings(max_examples=100)
    def test_update_no_args_identity(self, tok):
        """update() with no args returns token with same type and value."""
        updated = tok.update()
        assert updated.type == tok.type
        assert str(updated) == str(tok)

    @given(tok=tokens(), new_type=token_types)
    @settings(max_examples=100)
    def test_update_type_changes_type_only(self, tok, new_type):
        """update(type=t) changes type but preserves value and position metadata."""
        updated = tok.update(type=new_type)
        assert updated.type == new_type
        assert str(updated) == str(tok)
        assert updated.start_pos == tok.start_pos
        assert updated.line == tok.line
        assert updated.column == tok.column

    @given(tok=tokens(), new_value=token_values)
    @settings(max_examples=100)
    def test_update_value_changes_value_only(self, tok, new_value):
        """update(value=v) changes value but preserves type and position metadata."""
        updated = tok.update(value=new_value)
        assert updated.type == tok.type
        assert str(updated) == new_value
        assert updated.start_pos == tok.start_pos
        assert updated.line == tok.line
        assert updated.column == tok.column


# --- LineCounter ---

class TestLineCounter(unittest.TestCase):

    @given(text=st.text(max_size=200))
    @example(text="")
    @example(text="\n")
    @example(text="\n\n\n")
    @example(text="hello\nworld")
    @settings(max_examples=200)
    def test_line_count(self, text):
        """line increases by exactly the number of newlines in the fed text."""
        lc = LineCounter("\n")
        lc.feed(text)
        assert lc.line == 1 + text.count("\n")

    @given(a=st.text(max_size=100), b=st.text(max_size=100))
    @settings(max_examples=200)
    def test_feed_concat_equals_feed_sequential(self, a, b):
        """Feeding a+b at once equals feeding a then b."""
        lc1 = LineCounter("\n")
        lc1.feed(a + b)

        lc2 = LineCounter("\n")
        lc2.feed(a)
        lc2.feed(b)

        assert lc1.line == lc2.line
        assert lc1.column == lc2.column
        assert lc1.char_pos == lc2.char_pos


# --- get_regexp_width ---

class TestGetRegexpWidth(unittest.TestCase):

    @given(value=simple_regexes)
    @settings(max_examples=50)
    def test_min_le_max(self, value):
        """min_width is always <= max_width."""
        lo, hi = get_regexp_width(value)
        assert lo <= hi

    @given(value=simple_regexes)
    @settings(max_examples=50)
    def test_non_negative(self, value):
        """Both bounds are non-negative."""
        lo, hi = get_regexp_width(value)
        assert lo >= 0
        assert hi >= 0

    @given(value=st.text(min_size=1, max_size=20, alphabet="abcdefghijklmnopqrstuvwxyz"))
    @settings(max_examples=100)
    def test_literal_string_width_equals_length(self, value):
        """A literal string regex has width == len(value)."""
        import re
        escaped = re.escape(value)
        lo, hi = get_regexp_width(escaped)
        assert lo == len(value)
        assert hi == len(value)


# --- Tree traversal ---

class TestTreeTraversal(unittest.TestCase):

    @given(t=trees())
    @settings(max_examples=100)
    def test_both_traversals_visit_same_nodes(self, t):
        """iter_subtrees and iter_subtrees_topdown visit the same set of nodes."""
        bottom_up = set(id(n) for n in t.iter_subtrees())
        top_down = set(id(n) for n in t.iter_subtrees_topdown())
        assert bottom_up == top_down

    @given(t=trees())
    @settings(max_examples=100)
    def test_root_always_visited(self, t):
        """Root node always appears in both traversals."""
        assert any(n is t for n in t.iter_subtrees())
        assert any(n is t for n in t.iter_subtrees_topdown())

    @given(t=trees())
    @settings(max_examples=100)
    def test_bottom_up_children_before_parent(self, t):
        """iter_subtrees (bottom-up): every child appears before its parent."""
        order = list(t.iter_subtrees())
        index = {id(n): i for i, n in enumerate(order)}
        for node in order:
            for child in node.children:
                if isinstance(child, Tree):
                    assert index[id(child)] < index[id(node)]


if __name__ == "__main__":
    unittest.main()
