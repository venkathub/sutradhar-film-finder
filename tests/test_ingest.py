from sutradhar import credits, wikipedia


def test_batched_splits_into_fixed_size_groups():
    assert list(wikipedia.batched(["a", "b", "c"], 2)) == [["a", "b"], ["c"]]


def test_merge_pages_combines_continuation_responses():
    first = {"query": {"pages": [
        {"title": "A", "pageid": 1, "pageprops": {"wikibase_item": "Q1"},
         "revisions": [{"revid": 10, "timestamp": "t", "slots": {"main": {"content": "text A"}}}]},
        {"title": "B", "pageid": 2, "pageprops": {"wikibase_item": "Q2"}},   # content comes later
        {"title": "Gone", "missing": True},
    ]}}
    second = {"query": {"pages": [
        {"title": "A", "pageid": 1},
        {"title": "B", "pageid": 2,
         "revisions": [{"revid": 20, "timestamp": "t", "slots": {"main": {"content": "text B"}}}]},
    ]}}
    pages = {page["title"]: page for page in wikipedia.merge_pages([first, second])}
    assert pages["A"]["wikitext"] == "text A" and pages["A"]["qid"] == "Q1"
    assert pages["B"]["wikitext"] == "text B" and pages["B"]["revid"] == 20 and pages["B"]["qid"] == "Q2"
    assert pages["Gone"]["missing"] and pages["Gone"]["wikitext"] is None


def test_busy_payload_is_retried_but_other_errors_are_not():
    assert wikipedia._is_busy({"error": {"code": "maxlag"}})
    assert not wikipedia._is_busy({"error": {"code": "badtoken"}})
    assert not wikipedia._is_busy({"query": {}})


def test_credit_queries_use_the_expected_properties():
    assert "wdt:P57 ?v" in credits.entity_query("SCOPE", "P57")
    roles = credits.cast_role_query("SCOPE")
    assert "pq:P453" in roles and "pq:P4633" in roles


def test_ledger_keeps_earlier_groups_fixed(tmp_path):
    from sutradhar import ledger
    file = tmp_path / "ledger.json"
    assert ledger.groups(file, ["Q1", "Q2"]) == [["Q1", "Q2"]]
    assert ledger.groups(file, ["Q1", "Q2"]) == [["Q1", "Q2"]]
    assert ledger.groups(file, ["Q0", "Q1", "Q2", "Q3"]) == [["Q1", "Q2"], ["Q0", "Q3"]]
    assert ledger.prefix("list", 0) == "list" and ledger.prefix("list", 1) == "listg1"
