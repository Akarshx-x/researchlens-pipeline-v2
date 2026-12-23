from verify import split_sentences


def test_splits_after_terminal_punctuation_and_newlines():
    assert split_sentences("One. Two!\nThree? Four") == ["One.", "Two!", "Three?", "Four"]


def test_decimal_numbers_are_not_split():
    assert split_sentences("Latency is 62.5 ms. Done.") == ["Latency is 62.5 ms.", "Done."]


def test_blank_text_gives_no_sentences():
    assert split_sentences("  \n ") == []
