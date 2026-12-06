import pandas as pd

from sutradhar.seed import NOT_A_FILM_PAGE

from sutradhar.build import (CREDIT_COLUMNS, choose_source, compatible_names, pair_in_context, share_a_long_word, first_filled, identify, merge_credits, name_key,
                             pair_similar_names, pick_label, same_person_in_film)


def credit(**values):
    return {column: values.get(column) for column in CREDIT_COLUMNS}


def test_name_key_ignores_spacing_dots_and_accents():
    assert name_key("S. P. Balasubrahmanyam") == name_key("S.P. Balasubrahmanyam")
    assert name_key("Renée") == "renee"
    assert name_key(None) == ""
    assert name_key("அஜித்") == ""              # no Latin letters: never used for matching


def test_same_name_in_one_film_adopts_the_known_id():
    rows = pd.DataFrame([
        credit(movie_qid="Q1", role="cast", qid="Q100", name="Rajinikanth", source="wikidata"),
        credit(movie_qid="Q1", role="cast", name="Rajinikanth", character_name="Kabali", billing_order=1,
               source="wikipedia"),
        credit(movie_qid="Q2", role="cast", name="Rajinikanth", source="wikipedia"),
    ])
    found = identify(rows, {}, {})
    assert list(found["person_id"].fillna("-")) == ["Q100", "Q100", "-"]     # never matched across films


def test_a_name_under_two_ids_in_one_film_adopts_neither():
    rows = pd.DataFrame([
        credit(movie_qid="Q1", role="cast", qid="Q100", name="Ravi", source="wikidata"),
        credit(movie_qid="Q1", role="cast", qid="Q200", name="Ravi", source="wikidata"),
        credit(movie_qid="Q1", role="cast", name="Ravi", source="wikipedia"),
    ])
    assert identify(rows, {}, {})["person_id"].isna().sum() == 1


def test_imdb_name_id_maps_to_wikidata_person_or_stands_alone():
    rows = pd.DataFrame([
        credit(movie_qid="Q1", role="cast", nm="nm1", name="A", source="imdb"),
        credit(movie_qid="Q1", role="cast", nm="nm2", name="B", source="imdb"),
        credit(movie_qid="Q1", role="cast", name="B.", source="wikipedia"),
    ])
    found = identify(rows, {"nm1": "Q100"}, {"Q100": "nm1"})
    assert list(found["person_id"]) == ["Q100", "imdb:nm2", "imdb:nm2"]


def test_merge_keeps_wikipedia_character_and_lists_sources():
    rows = identify(pd.DataFrame([
        credit(movie_qid="Q1", role="cast", qid="Q100", name="Label", character_name="From Wikidata",
               source="wikidata"),
        credit(movie_qid="Q1", role="cast", qid="Q100", name="Shown", character_name="From Wikipedia",
               billing_order=2, source="wikipedia"),
        credit(movie_qid="Q1", role="cast", name="Extra", source="wikipedia", billing_order=3),
    ]), {}, {})
    merged = merge_credits(rows, ["movie_qid", "credit_key"]).set_index("credit_key")
    assert merged.loc["Q100", "character_name"] == "From Wikipedia"
    assert merged.loc["Q100", "sources"] == "wikipedia,wikidata"
    assert merged.loc["Q100", "billing_order"] == 2
    assert merged.loc["name:extra", "sources"] == "wikipedia"
    assert pd.isna(merged.loc["name:extra", "person_id"])


def test_remake_source_is_the_first_linked_film_not_the_language_or_director():
    language = {"qid": "Q1", "is_film": False, "is_work": False, "is_human": False}
    director = {"qid": "Q2", "is_film": False, "is_work": False, "is_human": True}
    novel = {"qid": "Q3", "is_film": False, "is_work": True, "is_human": False}
    film = {"qid": "Q4", "is_film": True, "is_work": True, "is_human": False}
    assert choose_source([language, director, novel, film], "remake") == film
    assert choose_source([language, director, novel, film], "based_on") == novel
    assert choose_source([language, director], "adaptation") is None


def test_first_filled_reports_where_each_value_came_from():
    value, origin = first_filled(("a", pd.Series([1, None, None], dtype="object")),
                                 ("b", pd.Series([9, 2, None], dtype="object")))
    assert list(value.fillna(0)) == [1, 2, 0]
    assert list(origin.fillna("-")) == ["a", "b", "-"]


def test_similar_spellings_are_one_person_but_a_shorter_name_is_not():
    assert same_person_in_film("Aadithya Bhaskar", "Adithya Bhaskar")
    assert same_person_in_film("Manon M", "M. Manon")
    assert same_person_in_film("Sindhanur Sandeep Nagalikar", "Sandeep Nagalikar Sindhanur")
    assert not same_person_in_film("Surya", "Surya Prakash")
    assert not same_person_in_film("Ravi", "Rani")                     # too short to trust


def test_a_name_resembling_two_candidates_is_left_alone():
    assert pair_similar_names(["Adithya Bhaskar"], ["Aadithya Bhaskar", "Aadithya Baskar"]) == {}
    assert pair_similar_names(["Adithya Bhaskar"], ["Aadithya Bhaskar", "Gouri Kishan"]) == {
        "Adithya Bhaskar": "Aadithya Bhaskar"}


def test_imdb_spelling_joins_the_wikipedia_credit_and_is_marked():
    rows = identify(pd.DataFrame([
        credit(movie_qid="Q1", role="cast", name="Aadithya Bhaskar", character_name="young Ram", billing_order=2,
               source="wikipedia"),
        credit(movie_qid="Q1", role="cast", nm="nm9", name="Adithya Bhaskar", source="imdb"),
        credit(movie_qid="Q1", role="cast", qid="Q5", name="Rajiv Kumar Biswas", source="wikidata"),
        credit(movie_qid="Q1", role="cast", nm="nm7", name="Rajiv Kumar Biswass", source="imdb"),
    ]), {}, {})
    merged = merge_credits(rows, ["movie_qid", "credit_key"]).set_index("credit_key")
    assert list(merged.index) == ["Q5", "imdb:nm9"]
    assert merged.loc["imdb:nm9", "sources"] == "wikipedia,imdb"
    assert merged["similar_name"].all()


def test_one_name_under_two_imdb_ids_is_not_joined_to_either():
    rows = pd.DataFrame([
        credit(movie_qid="Q1", role="cast", name="Vishal Tiwari", source="wikipedia"),
        credit(movie_qid="Q1", role="cast", nm="nm1", name="Vishal Tiwari", source="imdb"),
        credit(movie_qid="Q1", role="cast", nm="nm2", name="Vishal Tiwari", source="imdb"),
    ])
    found = identify(rows, {}, {})
    assert list(found["person_id"].fillna("-")) == ["-", "imdb:nm1", "imdb:nm2"]
    assert not found["similar_name"].any()


def test_label_for_an_item_with_no_english_label():
    assert pick_label([("hi", "पिकनिक (1989 फ़िल्म)"), ("nl", "Picnic")]) == ("Picnic", "nl")
    assert pick_label([("ta", "நன்றி"), ("hi", "पिकनिक (1989 फ़िल्म)")]) == ("पिकनिक", "hi")
    assert pick_label([]) is None


def test_list_pages_are_not_films():
    assert NOT_A_FILM_PAGE.search("List of Indian films of 2027")
    assert not NOT_A_FILM_PAGE.search("Listen... Amaya")


def test_compatible_names_need_context_but_accept_fuller_and_respelled_names():
    assert compatible_names("Sivam", "Sivam M")
    assert compatible_names("Ramkumar", "Ramkumar Subbaraman")
    assert compatible_names("Raghavan", "N. Ragavan")
    assert not compatible_names("P. Bhaskaran", "Vijay")
    assert not compatible_names("S. P. Muthuraman", "G. N. Rangarajan")
    assert not compatible_names("K.", "K. Balachander")            # an initial alone is not a name


def test_the_same_character_or_the_only_director_joins_two_spellings():
    loose = {"Asma Badar": ({"cast"}, "geetha"), "Jadesh Kumar": ({"director"}, ""), "Ravi": ({"cast"}, "")}
    open_ = {"Asma": ({"cast"}, "geetha"), "Jadesh Kumar Hampi": ({"director"}, ""), "Ravi Teja": ({"cast"}, "")}
    assert pair_in_context(loose, open_) == {"Asma Badar": "Asma", "Jadesh Kumar": "Jadesh Kumar Hampi"}
    # Two directors left on one side: no telling which is meant.
    assert pair_in_context({"Sivam": ({"director"}, "")},
                           {"Sivam M": ({"director"}, ""), "Sivam K": ({"director"}, "")}) == {}


def test_two_wikidata_items_for_one_person_become_one():
    rows = pd.DataFrame(
        [credit(movie_qid=film, role="cast", qid="Q28561318", name="Swaroop Kumar", source="wikipedia")
         for film in ("Q1", "Q2")]
        + [credit(movie_qid=film, role="cast", qid="Q130527279", nm="nm5", name="Swaroop Kumar", source="imdb")
           for film in ("Q1", "Q2")]
        + [credit(movie_qid="Q3", role="cast", qid="Q28561318", name="Swaroop Kumar", source="wikipedia"),
           credit(movie_qid="Q3", role="cast", qid="Q28561318", name="Swaroop Kumar", source="wikidata")])
    found = identify(rows, {}, {})
    assert found["person_id"].nunique() == 1
    assert found.attrs["aliases"][["alias_id", "person_id"]].values.tolist() == [["Q130527279", "Q28561318"]]


def test_a_link_to_a_namesake_is_corrected_in_that_film_only():
    rows = pd.DataFrame(
        [credit(movie_qid=f"Q{number}", role="cast", qid="Q900", nm="nm9", name="Kalpana", source="imdb")
         for number in range(1, 9)]
        + [credit(movie_qid=f"Q{number}", role="cast", qid="Q800", name="Kalpana", source="wikipedia")
           for number in range(11, 19)]
        + [credit(movie_qid="Q1", role="cast", qid="Q800", name="Kalpana", source="wikipedia")])
    found = identify(rows, {}, {})
    assert found.attrs["aliases"].empty                              # two people, both kept
    assert set(found.loc[found["movie_qid"] == "Q1", "person_id"]) == {"Q900"}
    assert set(found.loc[found["movie_qid"] == "Q11", "person_id"]) == {"Q800"}


def test_an_imdb_id_matched_by_name_in_two_films_is_that_person_everywhere():
    rows = pd.DataFrame(
        [credit(movie_qid=film, role="cast", qid="Q7", name="Meena Kumari", source="wikipedia") for film in ("Q1", "Q2")]
        + [credit(movie_qid=film, role="cast", nm="nm7", name="Meena Kumari", source="imdb") for film in ("Q1", "Q2", "Q3")])
    assert set(identify(rows, {}, {}, {"Q7": "Meena Kumari"})["person_id"]) == {"Q7"}
    # Without a Wikidata name that fits (a link that redirects to a duo's page), the third film stays apart.
    apart = identify(rows, {}, {}, {"Q7": "Nadeem–Shravan"})
    assert set(apart.loc[apart["movie_qid"] == "Q3", "person_id"]) == {"imdb:nm7"}


def test_initials_and_first_letters_must_agree():
    assert compatible_names("Arvind K.", "Arvind Kumar")
    assert not compatible_names("Rahul H.A", "Rahul Deva")
    assert share_a_long_word("Aneel Kanneganti", "Ani Kanneganti")
    assert not share_a_long_word("Manoj Shaw", "Manoj Gupta")
    assert not share_a_long_word("Faizuddin Ahmed", "Tarikuddin Ahmed")


def test_a_director_and_an_actor_of_one_name_keep_their_own_ids():
    rows = pd.DataFrame([
        credit(movie_qid="Q1", role="director", name="Deepan Chakravarthy", source="wikipedia"),
        credit(movie_qid="Q1", role="director", nm="nm1", name="Deepan Chakravarthy", source="imdb"),
        credit(movie_qid="Q1", role="cast", nm="nm2", name="Deepan Chakravarthy", source="imdb"),
    ])
    found = identify(rows, {}, {})
    assert list(found["person_id"]) == ["imdb:nm1", "imdb:nm1", "imdb:nm2"]
