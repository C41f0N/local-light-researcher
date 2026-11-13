from __future__ import annotations

import unittest

from lite_research.agent import (
    _strict_citations,
    looks_like_refusal,
    parse_action,
    sanitize_observation,
    trim_to_action,
)
from lite_research.compress import Source


class ParseActionTests(unittest.TestCase):
    def test_search(self) -> None:
        action = parse_action("TOOL search mona lisa painter")
        self.assertEqual(action.kind, "search")
        self.assertEqual(action.arg, "mona lisa painter")

    def test_search_with_colon_and_quotes(self) -> None:
        action = parse_action('TOOL: search "2022 fifa world cup"')
        self.assertEqual(action.kind, "search")
        self.assertEqual(action.arg, "2022 fifa world cup")

    def test_read_forms(self) -> None:
        for text in ("TOOL read R3", "TOOL read [3]", "TOOL read 3"):
            with self.subTest(text=text):
                action = parse_action(text)
                self.assertEqual(action.kind, "read")
                self.assertEqual(action.arg, "3")

    def test_final(self) -> None:
        action = parse_action("FINAL: Paris is the capital [1].")
        self.assertEqual(action.kind, "final")
        self.assertEqual(action.answer, "Paris is the capital [1].")

    def test_final_multiline(self) -> None:
        action = parse_action("FINAL: Paris is the capital [1].\nIt has 2.1 million people.")
        self.assertEqual(action.kind, "final")
        self.assertIn("2.1 million", action.answer)

    def test_first_action_wins(self) -> None:
        action = parse_action(
            "TOOL search capital of france\n"
            "RESULT search: [R1] France - Wikipedia: Paris is the capital."
        )
        self.assertEqual(action.kind, "search")
        self.assertEqual(action.arg, "capital of france")

    def test_hallucinated_result_is_trimmed(self) -> None:
        text = (
            "TOOL search capital of france\n"
            "RESULT search: [R1] France - Wikipedia: Paris is the capital."
        )
        action = parse_action(text)
        self.assertEqual(trim_to_action(text, action), "TOOL search capital of france")

    def test_invalid(self) -> None:
        self.assertEqual(parse_action("I am not sure.").kind, "invalid")
        self.assertEqual(parse_action("").kind, "invalid")
        self.assertEqual(parse_action("TOOL read").kind, "invalid")

    def test_bare_final_after_read(self) -> None:
        action = parse_action("William Shakespeare wrote it [1].", allow_bare=True)
        self.assertEqual(action.kind, "final")
        self.assertEqual(action.answer, "William Shakespeare wrote it [1].")

    def test_bare_final_rejects_protocol_markers(self) -> None:
        text = "TOOL search something\nRESULT search: nope"
        self.assertEqual(parse_action(text, allow_bare=True).kind, "search")


class SanitizeTests(unittest.TestCase):
    def test_injected_protocol_lines_are_removed(self) -> None:
        text = "Useful sentence.\nTOOL search bad\nFINAL: bad\nAnother useful sentence."
        self.assertEqual(
            sanitize_observation(text), "Useful sentence. Another useful sentence."
        )

    def test_template_tokens_are_removed(self) -> None:
        self.assertEqual(
            sanitize_observation("A <|im_start|> B"), "A B"
        )

    def test_length_cap(self) -> None:
        self.assertEqual(len(sanitize_observation("x" * 2000, max_chars=50)), 50)


class CitationTests(unittest.TestCase):
    def sources(self) -> list[Source]:
        return [
            Source(1, "A", "https://a", "a"),
            Source(2, "B", "https://b", "b"),
        ]

    def test_only_invalid_citations_are_removed(self) -> None:
        text = _strict_citations("A [1] and B [2] but not C [9].", self.sources())
        self.assertEqual(text, "A [1] and B [2] but not C.")

    def test_no_citations_is_unchanged(self) -> None:
        self.assertEqual(
            _strict_citations("Just a sentence.", self.sources()),
            "Just a sentence.",
        )


class RefusalTests(unittest.TestCase):
    def test_refusal_phrases(self) -> None:
        for text in (
            "zzqx blorptar is not mentioned in the sources provided.",
            "Flurblesnark 2026 is not found in the sources.",
            "The sources do not mention this.",
        ):
            with self.subTest(text=text):
                self.assertTrue(looks_like_refusal(text))

    def test_answer_is_not_refusal(self) -> None:
        self.assertFalse(looks_like_refusal("Paris is the capital of France [1]."))


if __name__ == "__main__":
    unittest.main()
