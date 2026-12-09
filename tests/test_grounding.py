from grounded_tailor.grounding import bullet_issues, coverage, mentions, numbers, parse_json_object, split_skills

RESUME = "- Built APIs in Python for 14 teams\n- Ran Postgres on AWS EC2; cut latency 900 ms to 120 ms"


def test_numbers_ignore_words_and_normalize_commas():
    assert numbers("cut 4,581 fragments to 1, 40% faster on EC2") == {"4581", "1", "40%"}


def test_mentions_is_whole_token():
    assert mentions("Go", "wrote Go services")
    assert not mentions("Go", "worked at Google")
    assert mentions("C++", "modern C++ code")
    assert mentions("node.js", "Node.js tooling")


def test_split_skills():
    assert split_skills(["Python", "Kubernetes", "AWS"], RESUME) == (["Python", "AWS"], ["Kubernetes"])


def test_bullet_issues_flags_invented_number_and_gap_claim():
    issues = bullet_issues("Led 12 engineers on Kubernetes for 14 teams", RESUME, ["Kubernetes"])
    assert any("'12'" in i for i in issues)
    assert any("Kubernetes" in i for i in issues)
    assert not any("'14'" in i for i in issues)


def test_grounded_bullet_has_no_issues():
    assert bullet_issues("Cut Postgres latency from 900 ms to 120 ms on AWS", RESUME, ["Kubernetes"]) == []


def test_coverage():
    assert coverage(["Python APIs"], ["Python", "AWS"]) == 0.5
    assert coverage([], []) == 1.0


def test_parse_json_object_tolerates_fences():
    assert parse_json_object('```json\n{"skills": ["Python"]}\n```') == {"skills": ["Python"]}
