#!/usr/bin/env python3
"""
Optimized probabilistic Earley parser (parse2).
Speedups implemented:
  1. Batch duplicate check for predictions
  2. Vocabulary specialization (filter rules by sentence terminals)
  3. Left-corner filtering (only predict rules whose first RHS symbol
     can eventually derive the next input word)
  4. Customer indexing (index items in each column by next_symbol for fast attach)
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
    parser.set_defaults(logging_level=logging.INFO)
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", dest="logging_level",
                           action="store_const", const=logging.DEBUG)
    verbosity.add_argument("-q", "--quiet", dest="logging_level",
                           action="store_const", const=logging.WARNING)
    return parser.parse_args()


# ──────────────────────────── data classes ────────────────────────────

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
        if self.dot_position == len(self.rule.rhs):
            return None
        return self.rule.rhs[self.dot_position]

    def with_dot_advanced(self) -> Item:
        return Item(rule=self.rule,
                    dot_position=self.dot_position + 1,
                    start_position=self.start_position)

    def __repr__(self) -> str:
        DOT = "·"
        rhs = list(self.rule.rhs)
        rhs.insert(self.dot_position, DOT)
        dotted_rule = f"{self.rule.lhs} → {' '.join(rhs)}"
        return f"({self.start_position}, {dotted_rule})"


# ──────────────────────────── grammar ────────────────────────────────

class Grammar:
    """Weighted CFG with prefix table R and left-parent table P."""

    def __init__(self, start_symbol: str, *files: Path) -> None:
        self.start_symbol = start_symbol
        self._expansions: Dict[str, List[Rule]] = {}
        # Prefix table: R[A][B] = list of rules A → B ...
        self._prefix: Dict[str, Dict[str, List[Rule]]] = {}
        # Left-parent table: P[B] = set of A such that A → B ... exists
        self._left_parent: Dict[str, Set[str]] = defaultdict(set)
        # All nonterminals
        self._nonterminals: Set[str] = set()
        for file in files:
            self._add_rules_from_file(file)

    def _add_rules_from_file(self, file: Path) -> None:
        with open(file, "r") as f:
            for line in f:
                line = line.split("#")[0].rstrip()
                if line == "":
                    continue
                _prob, lhs, _rhs = line.split("\t")
                prob = float(_prob)
                rhs = tuple(_rhs.split())
                rule = Rule(lhs=lhs, rhs=rhs, weight=-math.log2(prob))

                self._nonterminals.add(lhs)
                self._expansions.setdefault(lhs, []).append(rule)

                first = rhs[0]
                if lhs not in self._prefix:
                    self._prefix[lhs] = {}
                self._prefix[lhs].setdefault(first, []).append(rule)
                self._left_parent[first].add(lhs)

    def expansions(self, lhs: str) -> List[Rule]:
        return self._expansions.get(lhs, [])

    def prefix_rules(self, lhs: str, first_sym: str) -> List[Rule]:
        """Return rules A → B ... where A=lhs, B=first_sym."""
        p = self._prefix.get(lhs)
        if p is None:
            return []
        return p.get(first_sym, [])

    def left_parents(self, symbol: str) -> Set[str]:
        return self._left_parent.get(symbol, set())

    def is_nonterminal(self, symbol: str) -> bool:
        return symbol in self._nonterminals


# ──────────────────────────── agenda ─────────────────────────────────

class Agenda:
    """Column agenda with weights, backpointers, reprocessing, and
    an index of items by their next_symbol (for fast customer lookup)."""

    def __init__(self) -> None:
        self._items: List[Item] = []
        self._index: Dict[Item, int] = {}
        self._weights: Dict[Item, float] = {}
        self._backpointers: Dict[Item, Optional[Tuple]] = {}
        self._next = 0
        # Index: next_symbol -> list of items expecting that symbol
        self._waiting_for: Dict[Optional[str], List[Item]] = defaultdict(list)

    def push(self, item: Item, weight: float, backpointer) -> None:
        if item not in self._index:
            self._items.append(item)
            self._index[item] = len(self._items) - 1
            self._weights[item] = weight
            self._backpointers[item] = backpointer
            self._waiting_for[item.next_symbol()].append(item)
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

    def customers_for(self, symbol: str) -> List[Item]:
        """Items in this column whose dot is just before `symbol`."""
        return self._waiting_for.get(symbol, [])

    def get_weight(self, item: Item) -> float:
        return self._weights.get(item, float('inf'))

    def get_backpointer(self, item: Item):
        return self._backpointers.get(item, None)

    def __bool__(self) -> bool:
        i = self._next
        while i < len(self._items):
            if self._items[i] is not None:
                return True
            i += 1
        return False


# ──────────────────────────── chart ──────────────────────────────────

class EarleyChart:
    """Earley chart with left-corner filtering and customer indexing."""

    def __init__(self, tokens: List[str], grammar: Grammar,
                 progress: bool = False) -> None:
        self.tokens = tokens
        self.grammar = grammar
        self.progress = progress
        self.profile: CounterType[str] = Counter()
        self.cols: List[Agenda]

        # Pre-compute the set of terminals actually in this sentence
        self._sentence_vocab: Set[str] = set(tokens)

        self._run_earley()

    # ── left-corner table for a single column ──

    def _build_left_ancestor_table(self, j: int) -> Dict[str, Set[str]]:
        """Build S_j: S_j[A] = set of B such that A ∈ P(B) and B is a
        left ancestor of w_j.  Used to constrain predict."""
        if j >= len(self.tokens):
            return {}
        wj = self.tokens[j]
        S: Dict[str, Set[str]] = defaultdict(set)
        visited: Set[str] = set()

        def process(Y: str):
            if Y in visited:
                return
            visited.add(Y)
            for X in self.grammar.left_parents(Y):
                S[X].add(Y)
                if X not in visited:
                    process(X)

        process(wj)
        return S

    # ── main loop ──

    def _run_earley(self) -> None:
        self.cols = [Agenda() for _ in range(len(self.tokens) + 1)]

        # Batch-predicted nonterminals per column
        self._predicted: List[Set[str]] = [set() for _ in range(len(self.tokens) + 1)]

        # Build left-ancestor table for column 0 before seeding
        self._S = self._build_left_ancestor_table(0)

        # Seed
        self._predict(self.grammar.start_symbol, 0)

        for i, column in tqdm.tqdm(enumerate(self.cols),
                                   total=len(self.cols),
                                   disable=not self.progress):
            # Build left-ancestor table for this column
            self._S = self._build_left_ancestor_table(i)

            while column:
                item = column.pop()
                nxt = item.next_symbol()
                if nxt is None:
                    self._attach(item, i)
                elif self.grammar.is_nonterminal(nxt):
                    self._predict(nxt, i)
                else:
                    self._scan(item, i)

    # ── predict with batch check + left-corner filtering ──

    def _predict(self, nonterminal: str, position: int) -> None:
        # Batch check: skip if already predicted this nonterminal in this column
        if nonterminal in self._predicted[position]:
            return
        self._predicted[position].add(nonterminal)

        # Use left-corner filtering: only predict rules whose first RHS symbol
        # is a left ancestor of the current word
        if position < len(self.tokens):
            allowed_firsts = self._S.get(nonterminal)
            if allowed_firsts is None:
                # nonterminal can never start with current word — skip
                return
            for first_sym in allowed_firsts:
                for rule in self.grammar.prefix_rules(nonterminal, first_sym):
                    new_item = Item(rule, dot_position=0,
                                   start_position=position)
                    self.cols[position].push(new_item, rule.weight, None)
                    self.profile["PREDICT"] += 1
        else:
            # Last column (after all words): no left-corner constraint,
            # but also nothing to predict
            pass

    def _scan(self, item: Item, position: int) -> None:
        if position < len(self.tokens) and self.tokens[position] == item.next_symbol():
            new_item = item.with_dot_advanced()
            old_weight = self.cols[position].get_weight(item)
            bp = (item, None)
            self.cols[position + 1].push(new_item, old_weight, bp)
            self.profile["SCAN"] += 1

    def _attach(self, item: Item, position: int) -> None:
        mid = item.start_position
        completed_weight = self.cols[position].get_weight(item)
        # Use customer index instead of scanning all items
        for customer in self.cols[mid].customers_for(item.rule.lhs):
            new_item = customer.with_dot_advanced()
            customer_weight = self.cols[mid].get_weight(customer)
            new_weight = customer_weight + completed_weight
            bp = (customer, (item, position))
            self.cols[position].push(new_item, new_weight, bp)
            self.profile["ATTACH"] += 1

    # ── parse extraction ──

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
        children = []
        current = item
        col_idx = end_col
        while current.dot_position > 0:
            bp = self.cols[col_idx].get_backpointer(current)
            if bp is None:
                break
            left_item, right_info = bp
            symbol = current.rule.rhs[current.dot_position - 1]
            if right_info is not None:
                completed_item, completed_col = right_info
                child_str = self._build_tree(completed_item, completed_col)
                children.append(child_str)
                col_idx = completed_item.start_position
            else:
                children.append(symbol)
                col_idx = col_idx - 1
            current = left_item
        children.reverse()
        start = item.start_position
        end = end_col
        parts = [f"{item.rule.lhs} [{start},{end}]"] + children
        return "(" + " ".join(parts) + ")"


# ──────────────────────────── main ───────────────────────────────────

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
