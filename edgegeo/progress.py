"""Causal clause weights for the single-frame candidate geometry reader."""
from dataclasses import dataclass
from functools import lru_cache
import math
import re
from weakref import WeakKeyDictionary

import torch
from torch import nn


_ACTIONS = (
    r"go|walk|turn|continue|head|move|take|enter|exit|pass|cross|stop|wait|"
    r"proceed|follow|bear|veer|leave|keep|make|step|advance|face|climb|descend|"
    r"navigate|travel|open|stand|reach|look"
)
_BOUNDARY = re.compile(
    r"[.!?;]\s+|\b(?:and\s+)?(?:then|afterwards)\b\s*,?\s*"
    rf"|(?:,\s*|\band\s+|\bnext\s*,?\s+)(?=(?:{_ACTIONS})\b)", re.IGNORECASE,
)

_WORD = re.compile(r"\b\w+\b")


class InstructionClauses:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.special_ids = set(tokenizer.all_special_ids)

    @lru_cache(maxsize=1024)
    def split(self, ids):
        pieces = self.tokenizer.convert_ids_to_tokens(list(ids))
        text = ""
        positions = []
        for index, (token_id, piece) in enumerate(zip(ids, pieces)):
            if token_id in self.special_ids:
                continue
            piece = piece.replace("▁", " ")
            start = len(text) + len(piece) - len(piece.lstrip())
            text += piece
            if piece.strip():
                positions.append((index, start))
        if not ids:
            raise ValueError("Progress requires a nonempty instruction")
        if not positions:
            return (tuple(range(len(ids))),)
        cuts = []
        last = 0
        for match in _BOUNDARY.finditer(text):
            cut = match.start() if match.group()[0].isalpha() else match.end()
            if len(_WORD.findall(text[last:cut])) >= 2 and len(_WORD.findall(text[cut:])) >= 2:
                cuts.append(cut)
                last = cut
        clauses = [[] for _ in range(len(cuts) + 1)]
        for index, start in positions:
            clauses[sum(start >= cut for cut in cuts)].append(index)
        return tuple(tuple(clause) for clause in clauses if clause)


@dataclass
class StepState:
    hidden: torch.Tensor
    probability: torch.Tensor
    position: tuple
    heading: float


class ClauseProgress(nn.Module):
    """Keep a causal distribution over ordered instruction clauses."""

    def __init__(self, nav_size, width=96):
        super().__init__()
        self.visual = nn.Sequential(nn.LayerNorm(nav_size), nn.Linear(nav_size, width), nn.GELU())
        self.recurrence = nn.GRUCell(width + 5, width)
        self.language = nn.Sequential(nn.LayerNorm(nav_size), nn.Linear(nav_size, width))
        self.advance = nn.Linear(width, 1)
        nn.init.constant_(self.advance.bias, -1.5)
        self.states = WeakKeyDictionary()

    def forward(self, graph, visual, words, clauses, position, heading):
        previous = self.states.get(graph)
        position = tuple(map(float, position))
        heading = float(heading)
        motion = (0., 0., 0., 0., 0.)
        if previous is not None:
            dx, dy, dz = (p - q for p, q in zip(position, previous.position))
            sine, cosine = math.sin(previous.heading), math.cos(previous.heading)
            turn = heading - previous.heading
            motion = (dx * cosine - dz * sine, -dx * sine - dz * cosine, dy,
                      math.sin(turn), 1. - math.cos(turn))
        with torch.cuda.amp.autocast(enabled=False):
            observed = self.visual(visual.detach().float())
            hidden = self.recurrence(
                torch.cat((observed, observed.new_tensor(motion))).unsqueeze(0),
                None if previous is None else previous.hidden.unsqueeze(0),
            ).squeeze(0)
            words = words.detach().float()
            index = [index for clause in clauses for index in clause]
            assignment = [clause_id for clause_id, clause in enumerate(clauses) for _ in clause]
            index = torch.as_tensor(index, dtype=torch.long, device=words.device)
            assignment = torch.as_tensor(assignment, dtype=torch.long, device=words.device)
            lengths = words.new_tensor([len(clause) for clause in clauses])
            if previous is None:
                probability = words.new_zeros(len(clauses))
                probability[0] = 1.
            elif len(clauses) > 1 and any(abs(value) > 1e-3 for value in motion):
                clause_means = words.new_zeros((len(clauses), words.size(-1))).index_add(
                    0, assignment, words.index_select(0, index)
                ) / lengths[:, None]
                advance = self.advance(torch.tanh(self.language(clause_means[:-1]) + hidden)).squeeze(-1).sigmoid()
                moved = previous.probability[:-1] * advance
                probability = (previous.probability - nn.functional.pad(moved, (0, 1))
                               + nn.functional.pad(moved, (1, 0)))
            else:
                probability = previous.probability

            following = nn.functional.pad(probability[:-1], (1, 0))
            following = following + nn.functional.pad(probability[-1:], (len(clauses) - 1, 0))
            clause_prior = (probability + .5 * following) / 1.5
            relative_weight = .9 * len(index) * (clause_prior / lengths).index_select(0, assignment) + .1
            log_prior = words.new_zeros(words.size(0))
            if len(clauses) > 1:
                log_prior = log_prior.index_copy(0, index, relative_weight.log())
            self.states[graph] = StepState(hidden, probability, position, heading)
        return log_prior, probability
