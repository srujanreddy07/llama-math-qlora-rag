import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from evaluate_mlx import calculate, extract_answer, is_correct, wilson


def test_calculator_matches_calcx_output_style():
    assert calculate("253 + 143") == "396"
    assert calculate("1_212 + 3") == "1_215"
    assert calculate("86/9") == "86/9 = around 9.555556"
    assert calculate("floor(7/2)") == "3" and calculate("ceiling(7/2)") == "4"
    assert calculate("1.2*3") == "3.6"


def test_calculator_refuses_anything_but_arithmetic():
    for bad in ["__import__('os')", "open('x')", "2**1000", "a + 1"]:
        assert calculate(bad).startswith("ERROR")


def test_answer_extraction_and_scoring():
    assert extract_answer("<gadget>..</gadget>\n<result>10/3</result>\nAnswer: 10/3") == "10/3"
    assert extract_answer("so 9 + 6 = 15 balls") == "15"
    assert is_correct("1_212", "1212") and is_correct("3.33", "10/3") and not is_correct("14", "15")
    assert is_correct(None, "3") is False


def test_wilson_interval():
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
