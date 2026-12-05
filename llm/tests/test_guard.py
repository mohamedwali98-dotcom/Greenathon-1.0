from llm.guard import check


def test_rounded_quote_accepted_wrong_digit_rejected():
    assert check("Score 3.1 here", {3.14}) == []
    assert check("Score 3.2 here", {3.14}) == ["3.2"]


def test_integers_must_be_exact():
    assert check("7 items", {7.0}) == []
    assert check("3 items", {3.14}) == ["3"]


def test_percent_and_signs():
    assert check("up 45% and +2 items, -1 in Z3", {45.0, 2.0, 1.0}) == []


def test_numbers_inside_ids_ignored_and_sdg_allowed():
    assert check("Zone Z12 after flight F2 helps SDG 14 and SDG 15", set()) == []


def test_empty_and_numberless_text():
    assert check("", set()) == []
    assert check("Clean the beach.", set()) == []


def test_reports_every_offender():
    assert check("999 bottles and 0.77 m2", {1.0}) == ["999", "0.77"]
