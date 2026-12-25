"""
explainer.py
------------
Writes the human-readable coaching text: why the best move is best, and
what the opponent is threatening.

Two writers are available:

    Built-in (always works, no internet)
        Turns the facts from tactics.py and the engine numbers into short
        English sentences with simple rules.

    Gemini (optional)
        Sends the SAME facts as JSON to Google's Gemini model and asks it to
        phrase them like a friendly coach. The prompt forbids adding moves or
        tactics that are not in the facts, and the answer is rejected if it
        does not even mention the recommended move. If anything goes wrong
        (no key, no internet, quota, odd answer) we fall back to the built-in
        writer, so the app never breaks because of the LLM.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import chess

from .engine import EngineReport, format_score
from .tactics import (MoveFacts, checks_available, color_name, hanging_pieces, move_facts,
                      pinned_pieces, threat_facts)


@dataclass
class Explanation:
    """
    Final coaching text.

    Attributes:
        text: Markdown text shown to the user.
        source: "gemini" or "built-in".
        warning: Why Gemini was not used, if it was requested ("" otherwise).
    """

    text: str
    source: str
    warning: str = ""


# --------------------------------------------------------------------------
# Collecting facts
# --------------------------------------------------------------------------

def verdict(score_cp: int, mate: int | None, turn: chess.Color) -> str:
    """
    Put an evaluation into words.

    Args:
        score_cp: Centipawns for the side to move.
        mate: Mate distance for the side to move, or None.
        turn: Side to move.

    Returns:
        e.g. "White is winning", "the position is about equal".
    """
    if mate is not None:
        winner = turn if mate > 0 else (not turn)
        return f"{color_name(winner)} has a forced mate"
    white_cp = score_cp if turn == chess.WHITE else -score_cp
    leader = "White" if white_cp > 0 else "Black"
    size = abs(white_cp)
    if size < 50:
        return "the position is about equal"
    if size < 150:
        return f"{leader} is slightly better"
    if size < 300:
        return f"{leader} is clearly better"
    return f"{leader} is winning"


def collect_facts(board: chess.Board, report: EngineReport) -> dict:
    """
    Gather every fact the explanation may use, in one JSON-friendly dict.

    Args:
        board: Analysed position.
        report: The engine's report for that position.

    Returns:
        Dict of facts (see the keys below). Empty dict if there is no move.
    """
    if not report.lines:
        return {}

    us, them = board.turn, not board.turn
    best = report.lines[0]
    threat = report.threat
    threat_move = threat.move if threat.level in ("serious", "minor") else None
    threat_is_mate = threat.mate is not None and threat.mate > 0
    best_facts = move_facts(board, best.move, best.pv, threat_move, threat.mate if threat_is_mate else None)

    alternatives = []
    for line in report.lines[1:]:
        alternatives.append({
            "move": line.san,
            "evaluation": format_score(line.score_cp, line.mate, us),
            "loses_vs_best_cp": max(0, best.score_cp - line.score_cp),
        })

    threat_info: dict = {"level": threat.level}
    if threat.move is not None:
        threat_info.update({
            "move": threat.san,
            "line": threat.pv_san,
            "mate_in": threat.mate if threat_is_mate else None,
            "material_won": threat.material_won,
            **threat_facts(board, threat.move),
        })
    if threat.level == "in_check":
        threat_info["checked_by"] = [f"{chess.piece_name(board.piece_type_at(sq))} on {chess.square_name(sq)}"
                                     for sq in board.checkers()]

    return {
        "engine": report.engine_name.split()[0] if report.engine_name else "The engine",
        "side_to_move": color_name(us),
        "opponent": color_name(them),
        "evaluation": format_score(best.score_cp, best.mate, us),
        "verdict": verdict(best.score_cp, best.mate, us),
        "best_move": {
            **best_facts.__dict__,
            "mate_in": best.mate if best.mate is not None and best.mate > 0 else None,
        },
        "main_line": best.pv_san,
        "alternatives": alternatives,
        "threat": threat_info,
        "your_loose_pieces": [f"{h.description} ({h.reason})" for h in hanging_pieces(board, us)],
        "your_pinned_pieces": pinned_pieces(board, us),
        "opponent_checks": checks_available(board, them),
    }


# --------------------------------------------------------------------------
# Built-in writer
# --------------------------------------------------------------------------

def _join(items: list[str]) -> str:
    """
    Join words like a person would: "a", "a and b", "a, b and c".

    Args:
        items: Words or phrases.

    Returns:
        One string.
    """
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _what_the_move_does(facts: MoveFacts, mate_in: int | None) -> list[str]:
    """
    Sentences describing what the best move does on the board.

    Args:
        facts: MoveFacts of the best move.
        mate_in: Mate distance if the move starts a forced mate.

    Returns:
        List of sentences.
    """
    sentences = []
    if facts.checkmate:
        return ["It is checkmate - the game ends right here."]
    if mate_in:
        sentences.append(f"It starts a forced checkmate in {mate_in}.")

    if facts.castling:
        sentences.append(f"Castling {facts.castling} tucks your king away and brings the rook into play.")
    elif facts.promotion:
        sentences.append(f"The pawn promotes to a {facts.promotion}.")

    action = []
    if facts.captured:
        action.append(f"takes the {facts.captured} on {facts.to_square}")
    if facts.discovered_check_by:
        action.append(f"uncovers a check from your {facts.discovered_check_by} (a discovered check)")
    elif facts.check:
        action.append("gives check")
    other_targets = [t for t in facts.targets if t != "the king"]
    if other_targets:
        together = facts.fork or facts.check or facts.discovered_check_by
        action.append(f"attacks {_join(other_targets)}" + (" at the same time" if together else ""))
    if action:
        sentences.append(f"Your {facts.piece} {_join(action)}.")
    if facts.fork:
        sentences.append("That is a double attack (a fork): your opponent cannot answer everything at once.")
    elif (facts.check or facts.discovered_check_by) and other_targets:
        sentences.append("Your opponent has to answer the check first, so the attacked piece is very likely lost.")

    if facts.sacrifice:
        sentences.append("It gives up material on purpose (a sacrifice) - the engine sees more than enough "
                         "in return.")
    elif facts.material_won >= 2 and not mate_in:
        sentences.append(f"Following the main line you end up about {facts.material_won} points of "
                         "material ahead.")
    elif facts.material_won == 1 and not mate_in:
        sentences.append("Following the main line you win a pawn.")

    if facts.saves:
        sentences.append(f"It also gets your {_join(facts.saves)} out of trouble.")
    if facts.stops_threat:
        sentences.append("It stops your opponent's main threat as well.")

    if not sentences:
        sentences.append("There is no immediate tactic here. It is a quiet move that improves your position "
                         "without giving your opponent any chances.")
    return sentences


def write_builtin(facts: dict) -> str:
    """
    Write the explanation with simple rules (no internet needed).

    Args:
        facts: Output of collect_facts().

    Returns:
        Markdown text.
    """
    best = facts["best_move"]
    move = MoveFacts(**{k: v for k, v in best.items() if k in MoveFacts.__dataclass_fields__})
    parts = [f"#### Why **{move.san}** is the best move"]
    parts.append(" ".join(_what_the_move_does(move, best.get("mate_in"))))

    alternatives = facts["alternatives"]
    if alternatives:
        second = alternatives[0]
        gap = second["loses_vs_best_cp"]
        if gap >= 150:
            parts.append(f"It is clearly the strongest choice: the next best move, {second['move']}, "
                         f"only scores {second['evaluation']} compared with {facts['evaluation']}.")
        elif gap >= 40:
            parts.append(f"{second['move']} ({second['evaluation']}) is a decent alternative, but "
                         f"{move.san} is more precise.")
        else:
            parts.append(f"{second['move']} ({second['evaluation']}) is almost as good, so you have a "
                         "choice here.")
    else:
        parts.append("It is the only sensible move in this position.")

    parts.append(f"{facts.get('engine', 'The engine')} rates the position **{facts['evaluation']}** after this move - "
                 f"{facts['verdict']}. Expected line: `{facts['main_line']}`")

    parts.append(f"#### Threats from {facts['opponent']}")
    parts.append(_threat_text(facts))
    return "\n\n".join(parts)


def _threat_text(facts: dict) -> str:
    """
    Describe the opponent's threats and any weak spots in your position.

    Args:
        facts: Output of collect_facts().

    Returns:
        Markdown text (bullet list).
    """
    threat = facts["threat"]
    opponent = facts["opponent"]
    bullets = []

    if facts["best_move"].get("checkmate"):
        return f"- Nothing {opponent} threatens matters here - you can checkmate right now."

    if threat["level"] == "in_check":
        bullets.append(f"You are in check from the {_join(threat.get('checked_by', []))}. "
                       "That has to be answered before anything else.")
    elif threat["level"] in ("serious", "minor") and threat.get("move"):
        what = []
        won = threat.get("material_won", 0)
        if threat.get("checkmate"):
            what.append("which would be checkmate")
        elif threat.get("mate_in"):
            what.append(f"starting a forced mate in {threat['mate_in']}")
        else:
            if threat.get("captures") and won >= 1:
                what.append(f"winning your {threat['captures']}")
            elif won >= 1:
                what.append(f"winning about {won} point{'s' if won > 1 else ''} of material")
            if threat.get("check"):
                what.append("with check")
        detail = f", {_join(what)}" if what else ""
        if threat["level"] == "serious":
            bullets.append(f"**Main threat:** if it were {opponent}'s move, they would play "
                           f"**{threat['move']}**{detail}.")
        else:
            bullets.append(f"{opponent} could play **{threat['move']}**{detail}. "
                           "It is a small threat, not an emergency.")
    else:
        bullets.append(f"{opponent} has no direct threat right now.")

    for loose in facts["your_loose_pieces"]:
        bullets.append(f"Your {loose} - keep an eye on it.")
    for pin in facts["your_pinned_pieces"]:
        bullets.append(f"Your {pin}, so it cannot move freely.")
    if facts["opponent_checks"]:
        bullets.append(f"Checks {opponent} has available: {', '.join(facts['opponent_checks'])}.")
    return "\n".join(f"- {b}" for b in bullets)


# --------------------------------------------------------------------------
# Gemini writer
# --------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a friendly chess coach explaining a position to a club player. "
    "Use ONLY the facts in the JSON you are given. Never add moves, pieces, squares, "
    "tactics or evaluations that are not in the facts. Keep every move exactly as written "
    "(standard algebraic notation). Write plain, encouraging English."
)


def build_prompt(facts: dict) -> str:
    """
    Build the user prompt sent to Gemini.

    Args:
        facts: Output of collect_facts().

    Returns:
        Prompt text.
    """
    best = facts["best_move"]["san"]
    return (
        "Facts about the position (JSON):\n"
        f"```json\n{json.dumps(facts, indent=2)}\n```\n\n"
        "Write two short sections in Markdown:\n"
        f"1. A heading '#### Why **{best}** is the best move', then 2-4 sentences.\n"
        f"2. A heading '#### Threats from {facts['opponent']}', then 1-4 bullet points.\n"
        "Mention the evaluation once. Maximum 170 words in total."
    )


def write_with_gemini(facts: dict, api_key: str, model: str) -> str:
    """
    Ask Gemini to phrase the facts as a coaching explanation.

    Args:
        facts: Output of collect_facts().
        api_key: Google AI Studio API key.
        model: Model id, e.g. "gemini-flash-latest".

    Returns:
        Markdown text from Gemini.

    Raises:
        RuntimeError: If the SDK is missing, the call fails, or the answer
            does not look trustworthy.
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError("The google-genai package is not installed.") from exc

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model,
            contents=build_prompt(facts),
            config=types.GenerateContentConfig(system_instruction=_SYSTEM_PROMPT, temperature=0.3),
        )
        text = (response.text or "").strip()
    except Exception as exc:  # network, quota, bad key, unknown model ...
        raise RuntimeError(f"Gemini request failed: {exc}") from exc

    # Cheap sanity checks against an off-topic or invented answer.
    best = facts["best_move"]["san"]
    if not text or best.rstrip("+#") not in text:
        raise RuntimeError("Gemini's answer did not mention the recommended move, so it was not used.")
    return text


def explain(board: chess.Board, report: EngineReport, use_gemini: bool = False,
            api_key: str = "", model: str = "gemini-flash-latest") -> tuple[Explanation, dict]:
    """
    Produce the explanation for an analysed position.

    Args:
        board: Analysed position.
        report: The engine's report.
        use_gemini: Try Gemini first when True.
        api_key: Gemini API key (needed when use_gemini is True).
        model: Gemini model id.

    Returns:
        (Explanation, facts dict). Facts are returned too so the app can show
        them in a "raw facts" panel.
    """
    if report.game_over:
        return Explanation(text=report.game_over, source="built-in"), {}

    facts = collect_facts(board, report)
    if not facts:
        return Explanation(text="The engine did not return a move for this position.", source="built-in"), {}

    warning = ""
    if use_gemini:
        if not api_key:
            warning = "Gemini is switched on but GEMINI_API_KEY is empty, so the built-in writer was used."
        else:
            try:
                return Explanation(text=write_with_gemini(facts, api_key, model), source="gemini"), facts
            except RuntimeError as exc:
                warning = f"{exc} The built-in writer was used instead."
    return Explanation(text=write_builtin(facts), source="built-in", warning=warning), facts
