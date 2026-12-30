from src.compare import compare_reading, normalize_words


PASSAGE = "They prayed in the temple"


def test_one_wrong_word():
    result = compare_reading(PASSAGE, "They prayed at the temple")
    assert len(result["mistakes"]) == 1
    mistake = result["mistakes"][0]
    assert mistake["type"] == "wrong"
    assert mistake["expected"] == "in"
    assert mistake["got"] == "at"
    assert mistake["position"] == 3
    assert result["accuracy_percent"] == 80.0
    assert result["completeness_percent"] == 100.0
    assert result["recommendation"] == "REDO"


def test_perfect_read():
    result = compare_reading(PASSAGE, "They prayed in the temple.")
    assert result["mistakes"] == []
    assert result["accuracy_percent"] == 100.0
    assert result["completeness_percent"] == 100.0
    assert result["recommendation"] == "APPROVE"
    assert result["confidence"] == "HIGH"


def test_empty_transcript():
    result = compare_reading(PASSAGE, "")
    assert result["accuracy_percent"] == 0.0
    assert result["completeness_percent"] == 0.0
    assert result["recommendation"] == "REDO"
    assert result["confidence"] == "LOW"
    assert len(result["mistakes"]) == 5
    assert all(item["type"] == "missed" for item in result["mistakes"])


def test_missing_sentence():
    passage = "They prayed in the temple. Then they went home."
    result = compare_reading(passage, "They prayed in the temple.")
    missed = [item["expected"] for item in result["mistakes"] if item["type"] == "missed"]
    assert missed == ["then", "they", "went", "home"]
    assert result["accuracy_percent"] == 55.56
    assert result["completeness_percent"] == 55.56
    assert result["recommendation"] == "REDO"


def test_extra_words():
    result = compare_reading(PASSAGE, "They prayed in the temple today please")
    extras = [item for item in result["mistakes"] if item["type"] == "extra"]
    assert [item["got"] for item in extras] == ["today", "please"]
    assert result["accuracy_percent"] == 100.0
    assert result["completeness_percent"] == 100.0
    assert result["recommendation"] == "APPROVE"


def test_fillers_are_ignored():
    assert normalize_words("They um prayed uh in the temple") == [
        "they",
        "prayed",
        "in",
        "the",
        "temple",
    ]
    result = compare_reading(PASSAGE, "They um prayed uh in the temple")
    assert result["mistakes"] == []
    assert result["accuracy_percent"] == 100.0


def test_low_confidence_near_threshold():
    # 5 of 6 words correct = 83.33, within 5 points of 85
    passage = "one two three four five six"
    result = compare_reading(passage, "one two three four five seven", pass_threshold=85)
    assert result["accuracy_percent"] == 83.33
    assert result["confidence"] == "LOW"
    assert result["recommendation"] == "REDO"
