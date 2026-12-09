from docintel.ingest.clean import clean_text


def test_joins_letter_hyphen_across_lines() -> None:
    raw = "The regula-\ntion applies to banks."
    assert clean_text(raw) == "The regulation applies to banks."


def test_keeps_numeric_ranges_split_across_lines() -> None:
    raw = "Updated for 2024-\n25."
    assert clean_text(raw) == "Updated for 2024-\n25."


def test_collapses_spaces_and_keeps_paragraphs() -> None:
    raw = "Line   one.\n\n\n\nLine two."
    assert clean_text(raw) == "Line one.\n\nLine two."


def test_empty_input() -> None:
    assert clean_text("") == ""
    assert clean_text("   \n\t  ") == ""
