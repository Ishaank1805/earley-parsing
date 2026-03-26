#!/usr/bin/env python3
"""
Probabilistic Earley parser that finds the minimum-weight (maximum-probability) parse.
Supports:
  - Span output for each constituent: (NP [0,2] (Det [0,1] the) (N [1,2] man))
  - Full chart dump (--chart): prints every item in every column
  - All parses (--all-parses): enumerates all complete parse trees with weights
"""

from __future__ import annotations
import argparse
import logging
import math
import sys
import tqdm
from dataclasses import dataclass
from pathlib import Path
from collections import Counter, defaultdict
from typing import Counter as CounterType, Iterable, List, Optional, Dict, Tuple, Set

log = logging.getLogger(Path(__file__).stem)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grammar", type=Path, help="Path to .gr file")
    parser.add_argument("sentences", type=Path, help="Path to .sen file")
    parser.add_argument("-s", "--start_symbol", type=str, default="ROOT")
    parser.add_argument("--progress", action="store_true", default=False)
    parser.add_argument("--chart", action="store_true", default=False,
                        help="Print the full Earley chart for each sentence")
    parser.add_argument("--all-parses", action="store_true", default=False,
                        help="Print all complete parses (not just the best)")
    parser.set_defaults(logging_level=logging.INFO)
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", dest="logging_level",
                           action="store_const", const=logging.DEBUG)
    verbosity.add_argument("-q", "--quiet", dest="logging_level",
                           action="store_const", const=logging.WARNING)
    return parser.parse_args()


class EarleyChart:
    """A chart for Earley's algorithm with weights and backpointers."""

    def __init__(self, tokens: List[str], grammar: Grammar,
                 progress: bool = False) -> None:
        self.tokens = tokens
        self.grammar = grammar
        self.progress = progress
        self.profile: CounterType[str] = Counter()
        self.cols: List[Agenda]
        self._run_earley()

    # ── result extraction: best parse ──

    def get_best_parse(self) -> Optional[Tuple[str, float]]:
        best_item = None
        best_weight = float('inf')
        for item in self.cols[-1].all():
            if (item.rule.lhs == self.grammar.start_symbol
                    and item.next_symbol() is None
                    and item.start_position == 0):
                w = self.cols[-1].get_weight(item)
                if w < best_weight:
                    best_weight = w
                    best_item = item
        if best_item is None:
            return None
        tree_str = self._build_tree(best_item, len(self.tokens))
        return (tree_str, best_weight)

    def _build_tree(self, item: Item, end_col: int) -> str:
        """Build parse tree using BEST backpointers."""
        children = []
        current = item
        col_idx = end_col
        while current.dot_position > 0:
            bp = self.cols[col_idx].get_backpointer(current)
            if bp is None:
                break
            left_item, right_info = bp
            if right_info is not None:
                completed_item, completed_col = right_info
                child_str = self._build_tree(completed_item, completed_col)
                children.append(child_str)
                col_idx = completed_item.start_position
            else:
                symbol = current.rule.rhs[current.dot_position - 1]
                children.append(symbol)
                col_idx = col_idx - 1
            current = left_item
        children.reverse()
        start = item.start_position
        end = end_col
        parts = [f"{item.rule.lhs} [{start},{end}]"] + children
        return "(" + " ".join(parts) + ")"

    # ── result extraction: ALL parses ──

    def get_all_parses(self) -> List[Tuple[str, float]]:
        """Enumerate all complete parse trees with their weights."""
        results = []
        for item in self.cols[-1].all():
            if (item.rule.lhs == self.grammar.start_symbol
                    and item.next_symbol() is None
                    and item.start_position == 0):
                trees = self._enumerate_trees(item, len(self.tokens))
                results.extend(trees)
        results.sort(key=lambda x: x[1])
        return results

    def _enumerate_trees(self, item: Item, end_col: int) -> List[Tuple[str, float]]:
        """Recursively enumerate ALL trees for an item using all stored backpointers."""
        if item.dot_position == 0:
            # Predicted item: single tree node, weight = rule weight
            start = item.start_position
            return [(f"({item.rule.lhs} [{start},{end_col}])", item.rule.weight)]

        all_bps = self.cols[end_col].get_all_backpointers(item)
        if not all_bps:
            return []

        results = []
        for bp_weight, left_item, right_info in all_bps:
            if right_info is not None:
                completed_item, completed_col = right_info
                # Enumerate all sub-trees for the completed constituent
                right_trees = self._enumerate_trees(
                    completed_item, completed_col)
                # Enumerate all sub-trees for the left portion
                left_trees = self._enumerate_trees(
                    left_item, completed_item.start_position)

                for left_str, left_w in left_trees:
                    for right_str, right_w in right_trees:
                        # Extract children from left_str and append right child
                        left_children = self._extract_children(left_str)
                        all_children = left_children + [right_str]
                        start = item.start_position
                        tree = (f"({item.rule.lhs} [{start},{end_col}] "
                                + " ".join(all_children) + ")")
                        total_w = left_w + right_w
                        results.append((tree, total_w))
            else:
                # Scan: terminal symbol
                symbol = item.rule.rhs[item.dot_position - 1]
                prev_col = end_col - 1
                left_trees = self._enumerate_trees(left_item, prev_col)
                for left_str, left_w in left_trees:
                    left_children = self._extract_children(left_str)
                    all_children = left_children + [symbol]
                    start = item.start_position
                    tree = (f"({item.rule.lhs} [{start},{end_col}] "
                            + " ".join(all_children) + ")")
                    results.append((tree, left_w))
        return results

    def _extract_children(self, tree_str: str) -> List[str]:
        """Extract children from a tree string like (NP [0,1] (N [0,1] time))."""
        # Remove outer parens and the "LHS [i,j]" prefix
        inner = tree_str[1:-1]  # strip ( and )
        # Find the end of the span annotation "]"
        bracket_end = inner.index(']') + 1
        children_str = inner[bracket_end:].strip()
        if not children_str:
            return []
        # Parse children respecting nested parentheses
        children = []
        depth = 0
        current = []
        for ch in children_str:
            if ch == '(':
                depth += 1
                current.append(ch)
            elif ch == ')':
                depth -= 1
                current.append(ch)
                if depth == 0:
                    children.append(''.join(current))
                    current = []
            elif ch == ' ' and depth == 0:
                token = ''.join(current).strip()
                if token:
                    children.append(token)
                current = []
            else:
                current.append(ch)
        token = ''.join(current).strip()
        if token:
            children.append(token)
        return children

    # ── chart dump ──

    def print_chart(self) -> None:
        n = len(self.tokens)
        words_display = " ".join(f"{i}:{w}" for i, w in enumerate(self.tokens))
        print(f"  Sentence: {words_display}")
        print(f"  Chart has {n + 1} columns (0 to {n})")
        print()
        for j in range(n + 1):
            if j < n:
                print(f"  === Column {j} (before '{self.tokens[j]}') ===")
            else:
                print(f"  === Column {j} (end) ===")
            items = self.cols[j].all()
            if not items:
                print(f"    (empty)")
            for item in items:
                w = self.cols[j].get_weight(item)
                DOT = "·"
                rhs = list(item.rule.rhs)
                rhs.insert(item.dot_position, DOT)
                dotted = f"{item.rule.lhs} → {' '.join(rhs)}"
                complete_marker = " ✓" if item.next_symbol() is None else ""
                print(f"    [{dotted}, {item.start_position}, {j}]"
                      f"  w={w:.4f}{complete_marker}")
            print()

    # ── Earley algorithm ──

    def _run_earley(self) -> None:
        self.cols = [Agenda() for _ in range(len(self.tokens) + 1)]
        self._predict(self.grammar.start_symbol, 0)
        for i, column in tqdm.tqdm(enumerate(self.cols),
                                   total=len(self.cols),
                                   disable=not self.progress):
            log.debug("")
            log.debug(f"Processing items in column {i}")
            while column:
                item = column.pop()
                nxt = item.next_symbol()
                if nxt is None:
                    log.debug(f"{item} => ATTACH")
                    self._attach(item, i)
                elif self.grammar.is_nonterminal(nxt):
                    log.debug(f"{item} => PREDICT")
                    self._predict(nxt, i)
                else:
                    log.debug(f"{item} => SCAN")
                    self._scan(item, i)

    def _predict(self, nonterminal: str, position: int) -> None:
        for rule in self.grammar.expansions(nonterminal):
            new_item = Item(rule, dot_position=0, start_position=position)
            self.cols[position].push(new_item, rule.weight, None)
            log.debug(f"\tPredicted: {new_item} in column {position}")
            self.profile["PREDICT"] += 1

    def _scan(self, item: Item, position: int) -> None:
        if position < len(self.tokens) and self.tokens[position] == item.next_symbol():
            new_item = item.with_dot_advanced()
            old_weight = self.cols[position].get_weight(item)
            bp = (old_weight, item, None)
            self.cols[position + 1].push(new_item, old_weight, bp)
            log.debug(f"\tScanned to get: {new_item} in column {position + 1}")
            self.profile["SCAN"] += 1

    def _attach(self, item: Item, position: int) -> None:
        mid = item.start_position
        completed_weight = self.cols[position].get_weight(item)
        for customer in self.cols[mid].all():
            if customer.next_symbol() == item.rule.lhs:
                new_item = customer.with_dot_advanced()
                customer_weight = self.cols[mid].get_weight(customer)
                new_weight = customer_weight + completed_weight
                bp = (new_weight, customer, (item, position))
                self.cols[position].push(new_item, new_weight, bp)
                log.debug(f"\tAttached to get: {new_item} in column {position}")
                self.profile["ATTACH"] += 1


class Agenda:
    """Agenda with weights, best backpointer, and ALL backpointers list."""

    def __init__(self) -> None:
        self._items: List[Item] = []
        self._index: Dict[Item, int] = {}
        self._weights: Dict[Item, float] = {}
        self._backpointers: Dict[Item, Optional[Tuple]] = {}  # best bp
        self._all_backpointers: Dict[Item, List[Tuple]] = defaultdict(list)
        self._next = 0

    def push(self, item: Item, weight: float, backpointer) -> None:
        if backpointer is not None:
            self._all_backpointers[item].append(backpointer)

        if item not in self._index:
            self._items.append(item)
            self._index[item] = len(self._items) - 1
            self._weights[item] = weight
            self._backpointers[item] = backpointer
        else:
            if weight < self._weights[item]:
                self._weights[item] = weight
                self._backpointers[item] = backpointer
                idx = self._index[item]
                if idx < self._next:
                    self._items.append(item)
                    self._index[item] = len(self._items) - 1
                    self._items[idx] = None

    def pop(self) -> Item:
        while self._next < len(self._items):
            item = self._items[self._next]
            self._next += 1
            if item is not None:
                return item
        raise IndexError

    def all(self) -> List[Item]:
        return list(self._index.keys())

    def get_weight(self, item: Item) -> float:
        return self._weights.get(item, float('inf'))

    def get_backpointer(self, item: Item):
        bp = self._backpointers.get(item, None)
        if bp is None:
            return None
        # bp is (weight, left_item, right_info) — return (left_item, right_info)
        return (bp[1], bp[2])

    def get_all_backpointers(self, item: Item) -> List[Tuple]:
        """Return all (weight, left_item, right_info) tuples."""
        return self._all_backpointers.get(item, [])

    def __bool__(self) -> bool:
        i = self._next
        while i < len(self._items):
            if self._items[i] is not None:
                return True
            i += 1
        return False


class Grammar:
    def __init__(self, start_symbol: str, *files: Path) -> None:
        self.start_symbol = start_symbol
        self._expansions: Dict[str, List[Rule]] = {}
        for file in files:
            self.add_rules_from_file(file)

    def add_rules_from_file(self, file: Path) -> None:
        with open(file, "r") as f:
            for line in f:
                line = line.split("#")[0].rstrip()
                if line == "":
                    continue
                _prob, lhs, _rhs = line.split("\t")
                prob = float(_prob)
                rhs = tuple(_rhs.split())
                rule = Rule(lhs=lhs, rhs=rhs, weight=-math.log2(prob))
                if lhs not in self._expansions:
                    self._expansions[lhs] = []
                self._expansions[lhs].append(rule)

    def expansions(self, lhs: str) -> Iterable[Rule]:
        return self._expansions.get(lhs, [])

    def is_nonterminal(self, symbol: str) -> bool:
        return symbol in self._expansions


@dataclass(frozen=True)
class Rule:
    lhs: str
    rhs: Tuple[str, ...]
    weight: float = 0.0
    def __repr__(self) -> str:
        return f"{self.lhs} → {' '.join(self.rhs)}"


@dataclass(frozen=True)
class Item:
    rule: Rule
    dot_position: int
    start_position: int

    def next_symbol(self) -> Optional[str]:
        assert 0 <= self.dot_position <= len(self.rule.rhs)
        if self.dot_position == len(self.rule.rhs):
            return None
        return self.rule.rhs[self.dot_position]

    def with_dot_advanced(self) -> Item:
        if self.next_symbol() is None:
            raise IndexError("Can't advance the dot past the end of the rule")
        return Item(rule=self.rule, dot_position=self.dot_position + 1,
                    start_position=self.start_position)

    def __repr__(self) -> str:
        DOT = "·"
        rhs = list(self.rule.rhs)
        rhs.insert(self.dot_position, DOT)
        dotted_rule = f"{self.rule.lhs} → {' '.join(rhs)}"
        return f"({self.start_position}, {dotted_rule})"


def main():
    args = parse_args()
    logging.basicConfig(level=args.logging_level)
    grammar = Grammar(args.start_symbol, args.grammar)

    with open(args.sentences) as f:
        for sentence in f.readlines():
            sentence = sentence.strip()
            if sentence != "":
                log.debug("=" * 70)
                log.debug(f"Parsing sentence: {sentence}")
                chart = EarleyChart(sentence.split(), grammar,
                                   progress=args.progress)

                if args.chart:
                    print(f"\n{'='*60}")
                    print(f"CHART for: {sentence}")
                    print(f"{'='*60}")
                    chart.print_chart()

                if args.all_parses:
                    parses = chart.get_all_parses()
                    if not parses:
                        print("NONE")
                    else:
                        print(f"\n--- All parses for: {sentence} ---")
                        for i, (tree_str, weight) in enumerate(parses, 1):
                            prob = 2 ** (-weight)
                            print(f"Parse {i}: probability = {prob:.6f}, "
                                  f"weight = {weight}")
                            print(tree_str)
                        print(f"--- Total: {len(parses)} parse(s) ---\n")
                else:
                    result = chart.get_best_parse()
                    if result is None:
                        print("NONE")
                    else:
                        tree_str, weight = result
                        print(tree_str)
                        print(weight)

                log.debug(f"Profile of work done: {chart.profile}")


if __name__ == "__main__":
    main()
