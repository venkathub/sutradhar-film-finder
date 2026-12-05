from sutradhar import seed

FILM_CLASSES = {"Q11424", "Q24862"}


def test_first_year_takes_earliest_valid_year():
    assert seed.first_year({"1995", "1994", "bad"}) == 1994
    assert seed.first_year(set()) is None


def test_pick_imdb_id_ignores_person_ids():
    assert seed.pick_imdb_id({"nm0000821", "tt0112870"}) == "tt0112870"
    assert seed.pick_imdb_id({"nm0000821"}) is None


def test_is_indian_film_requires_a_film_type():
    assert seed.is_indian_film({"Q11424"}, {"Q668"}, FILM_CLASSES)
    assert not seed.is_indian_film({"Q5398426"}, {"Q668"}, FILM_CLASSES)  # TV series


def test_build_edges_normalises_direction_and_keeps_indian_derived_only():
    attrs = {
        "based_on": [{"f": "Q1", "v": "Q9"}],
        "derivative_out": [{"f": "Q1", "v": "Q2"}],   # Q2 is based on Q1
        "derivative_in": [{"f": "Q3", "v": "Q8"}],    # Q3 is based on Q8
    }
    edges = seed.build_edges(attrs, film_qids={"Q1", "Q3"})
    assert {(d, s) for d, s, _ in edges} == {("Q1", "Q9"), ("Q3", "Q8")}


def test_build_item_table_assembles_one_row_per_item():
    attrs = {
        "types": [{"f": "Q1", "v": "Q11424"}],
        "label": [{"f": "Q1", "v": "Drishyam", "vLang": "en"}],
        "language": [{"f": "Q1", "v": "Q36236", "vLabel": "Malayalam"}],
        "country": [{"f": "Q1", "v": "Q668", "vLabel": "India"}],
        "imdb": [{"f": "Q1", "v": "tt3417422"}],
        "year": [{"f": "Q1", "v": "2013"}],
        "enwiki": [{"f": "Q1", "v": "Drishyam (2013 film)"}],
    }
    row = seed.build_item_table({"Q1"}, attrs).iloc[0]
    assert row["title_en"] == "Drishyam"
    assert row["year"] == 2013
    assert row["languages"] == ["Malayalam"]
    assert row["imdb_id"] == "tt3417422"


def test_pick_titles_prefers_english_then_mul():
    rows = [
        {"f": "Q1", "v": "Default", "vLang": "mul"},
        {"f": "Q1", "v": "English", "vLang": "en"},
        {"f": "Q2", "v": "Only default", "vLang": "mul"},
    ]
    assert seed.pick_titles(rows) == {"Q1": "English", "Q2": "Only default"}
