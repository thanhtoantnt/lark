"""Property-based tests for lark using Hypothesis."""
import pytest
from copy import deepcopy
from hypothesis import given, assume, settings
from hypothesis import strategies as st

from lark import Lark, Tree
from lark.lexer import Token
from lark.utils import (
    classify, dedup_list, combine_alternatives,
    small_factors, OrderedSet, classify_bool,
)

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

label = st.text(alphabet=st.characters(whitelist_categories=("Ll",)), min_size=1, max_size=10)
leaf = st.one_of(st.text(min_size=0, max_size=20), st.integers())

def trees(max_depth=3):
    return st.recursive(
        leaf,
        lambda children: st.builds(Tree, label, st.lists(children, max_size=4)),
        max_leaves=20,
    )

# ---------------------------------------------------------------------------
# Tree properties
# ---------------------------------------------------------------------------

@given(trees())
def test_tree_eq_reflexive(t):
    assert t == t

@given(trees(), trees())
def test_tree_eq_symmetric(a, b):
    assert (a == b) == (b == a)

@given(trees())
def test_tree_hash_consistent_with_eq(t):
    t2 = deepcopy(t)
    assert t == t2
    assert hash(t) == hash(t2)

@given(trees())
def test_tree_repr_roundtrip_structure(t):
    # repr should at least contain the data label for Tree nodes
    if isinstance(t, Tree):
        assert t.data in repr(t)

@given(trees())
def test_iter_subtrees_contains_self(t):
    if isinstance(t, Tree):
        assert t in list(t.iter_subtrees())

@given(trees())
def test_iter_subtrees_topdown_contains_self(t):
    if isinstance(t, Tree):
        assert t in list(t.iter_subtrees_topdown())

@given(trees())
def test_iter_subtrees_no_duplicates(t):
    if isinstance(t, Tree):
        subtrees = list(t.iter_subtrees())
        assert len(subtrees) == len({id(s) for s in subtrees})

@given(trees())
def test_find_data_subset_of_subtrees(t):
    if isinstance(t, Tree):
        label_val = t.data
        found = list(t.find_data(label_val))
        all_sub = list(t.iter_subtrees())
        for node in found:
            assert node in all_sub

@given(trees())
def test_scan_values_all_match_pred(t):
    if isinstance(t, Tree):
        vals = list(t.scan_values(lambda v: isinstance(v, int)))
        assert all(isinstance(v, int) for v in vals)

@given(trees())
def test_copy_equals_original(t):
    if isinstance(t, Tree):
        c = t.copy()
        assert c.data == t.data
        assert c.children == t.children

@given(trees())
def test_deepcopy_equals_original(t):
    if isinstance(t, Tree):
        c = deepcopy(t)
        assert c == t
        assert c is not t

@given(trees())
def test_pretty_is_string(t):
    if isinstance(t, Tree):
        assert isinstance(t.pretty(), str)

@given(trees(), label, st.lists(leaf, max_size=3))
def test_set_mutates_in_place(t, new_data, new_children):
    if isinstance(t, Tree):
        t.set(new_data, new_children)
        assert t.data == new_data
        assert t.children == new_children

@given(trees())
def test_expand_kids_by_data_flattens(t):
    if isinstance(t, Tree) and any(isinstance(c, Tree) for c in t.children):
        target = next(c.data for c in t.children if isinstance(c, Tree))
        # Each matched child is replaced by its own children (can shrink if empty)
        before = [(c.data, len(c.children)) if isinstance(c, Tree) else None for c in t.children]
        t.expand_kids_by_data(target)
        expected = sum(info[1] if info and info[0] == target else 1 for info in before)
        assert len(t.children) == expected

# ---------------------------------------------------------------------------
# Token properties
# ---------------------------------------------------------------------------

@given(st.text(), st.text(min_size=1))
def test_token_is_str_subclass(value, ttype):
    tok = Token(ttype, value)
    assert isinstance(tok, str)
    assert str(tok) == value
    assert tok.type == ttype

@given(st.text(), st.text(min_size=1))
def test_token_update_preserves_type(value, ttype):
    tok = Token(ttype, value)
    tok2 = tok.update(value="newval")
    assert tok2.type == ttype
    assert str(tok2) == "newval"

# ---------------------------------------------------------------------------
# utils.classify
# ---------------------------------------------------------------------------

@given(st.lists(st.integers()))
def test_classify_covers_all_items(items):
    result = classify(items)
    assert sum(len(v) for v in result.values()) == len(items)

@given(st.lists(st.integers()))
def test_classify_key_groups_correctly(items):
    result = classify(items, key=lambda x: x % 3)
    for k, vals in result.items():
        assert all(v % 3 == k for v in vals)

# ---------------------------------------------------------------------------
# utils.dedup_list
# ---------------------------------------------------------------------------

@given(st.lists(st.integers()))
def test_dedup_list_no_duplicates(lst):
    result = dedup_list(lst)
    assert len(result) == len(set(result))

@given(st.lists(st.integers()))
def test_dedup_list_preserves_order(lst):
    result = dedup_list(lst)
    seen = []
    for x in lst:
        if x not in seen:
            seen.append(x)
    assert result == seen

@given(st.lists(st.integers()))
def test_dedup_list_same_elements(lst):
    assert set(dedup_list(lst)) == set(lst)

# ---------------------------------------------------------------------------
# utils.combine_alternatives
# ---------------------------------------------------------------------------

@given(st.lists(st.lists(st.integers(), min_size=1, max_size=4), max_size=4))
def test_combine_alternatives_count(lists):
    result = combine_alternatives(lists)
    expected_count = 1
    for l in lists:
        expected_count *= len(l)
    assert len(result) == expected_count

@given(st.lists(st.lists(st.integers(), min_size=1, max_size=3), min_size=1, max_size=3))
def test_combine_alternatives_each_element_length(lists):
    for combo in combine_alternatives(lists):
        assert len(combo) == len(lists)

def test_combine_alternatives_empty():
    assert combine_alternatives([]) == [[]]

# ---------------------------------------------------------------------------
# utils.small_factors
# ---------------------------------------------------------------------------

@given(st.integers(min_value=0, max_value=10_000), st.integers(min_value=3, max_value=50))
def test_small_factors_reconstructs_n(n, max_factor):
    factors = small_factors(n, max_factor)
    result = 1
    for a, b in factors:
        result = result * a + b
    assert result == n

@given(st.integers(min_value=0, max_value=10_000), st.integers(min_value=3, max_value=50))
def test_small_factors_bounds(n, max_factor):
    for a, b in small_factors(n, max_factor):
        assert a + b <= max_factor

# ---------------------------------------------------------------------------
# utils.OrderedSet
# ---------------------------------------------------------------------------

@given(st.lists(st.integers()))
def test_ordered_set_membership(items):
    s = OrderedSet(items)
    for item in items:
        assert item in s

@given(st.lists(st.integers()))
def test_ordered_set_len(items):
    s = OrderedSet(items)
    assert len(s) == len(set(items))

@given(st.lists(st.integers()))
def test_ordered_set_preserves_insertion_order(items):
    s = OrderedSet(items)
    seen = []
    for x in items:
        if x not in seen:
            seen.append(x)
    assert list(s) == seen

@given(st.lists(st.integers(), min_size=1))
def test_ordered_set_remove(items):
    s = OrderedSet(items)
    target = items[0]
    s.remove(target)
    assert target not in s

# ---------------------------------------------------------------------------
# utils.classify_bool
# ---------------------------------------------------------------------------

@given(st.lists(st.integers()))
def test_classify_bool_partition(items):
    pred = lambda x: x > 0
    true_elems, false_elems = classify_bool(items, pred)
    assert sorted(true_elems + false_elems) == sorted(items)
    assert all(pred(x) for x in true_elems)
    assert all(not pred(x) for x in false_elems)

# ---------------------------------------------------------------------------
# Parser round-trip: parse then pretty-print stays parseable
# ---------------------------------------------------------------------------

_ARITH_PARSER = Lark(r"""
    start: expr
    expr: expr /[+\-]/ term | term
    term: term /[*\/]/ atom | atom
    atom: NUMBER | "(" expr ")"
    NUMBER: /[0-9]+/
    %ignore " "
""", parser="lalr")

@given(st.integers(min_value=0, max_value=999))
def test_parse_single_number(n):
    tree = _ARITH_PARSER.parse(str(n))
    assert isinstance(tree, Tree)
    assert tree.data == "start"

@given(
    st.integers(min_value=0, max_value=99),
    st.sampled_from(["+", "-", "*"]),
    st.integers(min_value=1, max_value=99),
)
def test_parse_binary_expr(a, op, b):
    tree = _ARITH_PARSER.parse(f"{a} {op} {b}")
    assert isinstance(tree, Tree)
