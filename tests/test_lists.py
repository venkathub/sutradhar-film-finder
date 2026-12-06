from sutradhar import lists


def test_is_indian_list_keeps_indian_lists_and_drops_other_countries():
    assert lists.is_indian_list("List of Tamil films of 1995")
    assert lists.is_indian_list("Lists of Hindi films")
    assert lists.is_indian_list("List of highest-grossing Indian films")
    assert not lists.is_indian_list("List of Albanian films")
    assert not lists.is_indian_list("List of Indonesian films")
    assert not lists.is_indian_list("List of Sri Lankan Tamil films")
    assert not lists.is_indian_list("List of Pakistani Punjabi-language films")
    assert lists.is_indian_list("List of Hyderabadi-language films")
    assert not lists.is_indian_list("Tamil cinema")


def test_list_language_and_year():
    assert lists.list_language_and_year("List of Tamil films of 1995") == ("Tamil", 1995)
    assert lists.list_language_and_year("List of Indian Bengali films of the 1960s") == ("Bengali", 1960)
    assert lists.list_language_and_year("List of Meitei-language films of 2019") == ("Meitei", 2019)
    assert lists.list_language_and_year("List of Indian films of 2024") == (None, 2024)
    assert lists.list_language_and_year("Lists of Hindi films") == ("Hindi", None)


def test_extract_entries_from_tables():
    wikitext = """Intro ''not in a table''
{| class="wikitable"
! Title !! Director !! Cast
|-
| ''[[Baasha]]'' || [[Suresh Krissna]] || [[Rajinikanth]]
|-
| ''[[muthu_(1995 film)|Muthu]]'' || K. S. Ravikumar || ''note''
|-
| ''Lost Film'' || Unknown ||
|-
| colspan="3" | '''1996'''
|-
| style="x" | [[Plain Link (film)|Plain Link]]<ref>source</ref> || x || y
|-
| Plain Text || x || y
|}
"""
    entries, unparsed = lists.extract_entries(wikitext)
    assert [tuple(entry)[:3] for entry in entries] == [
        ("Baasha", "Baasha", "table_italic"), ("Muthu", "Muthu (1995 film)", "table_italic"),
        ("Lost Film", None, "table_italic"), ("Plain Link", "Plain Link (film)", "table_column"),
        ("Plain Text", None, "table_column")]
    assert unparsed == 1                                    # the year heading row


def test_extract_entries_uses_the_title_column_when_it_is_not_first():
    wikitext = "{| class=wikitable\n! Year !! Film\n|-\n| 1952\n| [[Pasher Bari]]\n|-\n| 1953\n| Sharey Chuattor\n|}"
    entries, _ = lists.extract_entries(wikitext)
    assert [(e.label, e.target) for e in entries] == [("Pasher Bari", "Pasher Bari"), ("Sharey Chuattor", None)]


def test_extract_entries_from_bulleted_and_numbered_items():
    wikitext = """== A ==
* ''[[Addhuri]]'' (2012)
* ''A to Z'' (1998)
# ''Enna Tangadi'' (''My Sister'')
* [[Mala Ghevun Chala]]
** Director: [[Dada Kondke]]
* [[List of Kannada films of 1970]]
* Jilla Rowdy - 14.01.1993
* This sentence explains something. It is not a film title at all, clearly.
== See also ==
* ''[[Tulu cinema]]''
"""
    entries, unparsed = lists.extract_entries(wikitext)
    assert [tuple(entry)[:3] for entry in entries] == [
        ("Addhuri", "Addhuri", "item_italic"), ("A to Z", None, "item_italic"),
        ("Enna Tangadi", None, "item_italic"), ("Mala Ghevun Chala", "Mala Ghevun Chala", "item_link"), ("Jilla Rowdy", None, "item_text")]
    assert unparsed == 1


def test_linked_pages_merges_responses_and_follows_aliases():
    responses = [
        {"query": {"redirects": [{"from": "Old", "to": "New"}],
                   "pages": [{"title": "New", "pageprops": {"wikibase_item": "Q5"}}]}},
        {"query": {"pages": [{"title": "Red", "missing": True}]}},
    ]
    pages, aliases = lists.linked_pages(responses)
    assert pages["New"] == {"qid": "Q5", "missing": False}
    assert pages["Red"]["missing"] and aliases == {"Old": "New"}


def test_is_indian_list_film():
    assert lists.is_indian_list_film(set())            # no country recorded: assume Indian
    assert lists.is_indian_list_film({"Q668", "Q30"})
    assert not lists.is_indian_list_film({"Q30"})      # foreign film mentioned in a note


def test_extract_entries_handles_bold_italic_and_rowspan_tables():
    bold_italic = "{|\n! Rank !! Title\n|-\n| 1 || '''''[[Nagin (1954 film)|Nagin]]'''''\n|}"
    assert [tuple(e)[:3] for e in lists.extract_entries(bold_italic)[0]] == [("Nagin", "Nagin (1954 film)", "table_italic")]
    rowspan = ("{|\n! Year !! Title !! Director\n|-\n| rowspan=2 | 1971 || [[Manab aru Danab]] || A\n"
               "|-\n| [[Abhijan (1973 film)|Abhijan]] || [[Sujit Singha]]\n|}")
    assert [(e.label, e.found_by) for e in lists.extract_entries(rowspan)[0]] == [
        ("Manab aru Danab", "table_guess"), ("Abhijan", "table_guess")]


def test_wikipedia_url():
    assert lists.wikipedia_url("List of Tamil films of 1995") == "https://en.wikipedia.org/wiki/List_of_Tamil_films_of_1995"
    assert lists.wikipedia_url("Muthu (1995 film)") == "https://en.wikipedia.org/wiki/Muthu_(1995_film)"
    assert lists.wikipedia_url("What? & Why") == "https://en.wikipedia.org/wiki/What%3F_%26_Why"


def test_entries_carry_the_year_shown_with_them():
    table = ("{|\n! Title !! Director\n|-\n| colspan=2 | '''[[1980 in film|1980]]'''\n|-\n| [[Anuraag]] || A\n"
             "|-\n| colspan=2 | '''1981'''\n|-\n| Pujarini || B\n|}")
    assert [(e.label, e.year) for e in lists.extract_entries(table)[0]] == [("Anuraag", 1980), ("Pujarini", 1981)]
    year_column = "{|\n! Year !! Film\n|-\n| 1952 || [[Pasher Bari]]\n|}"
    assert lists.extract_entries(year_column)[0][0].year == 1952
    assert lists.extract_entries("* ''A to Z'' (1998)")[0][0].year == 1998


def test_list_year_range():
    assert lists.list_year_range("List of Tamil films of 1995") == (1995, 1995)
    assert lists.list_year_range("List of Odia films of the 1980s") == (1980, 1989)
    assert lists.list_year_range("List of Assamese films before 2000") == (0, 1999)
    assert lists.list_year_range("List of Kannada-language films") is None


def test_candidate_titles_most_specific_first():
    assert lists.candidate_titles("Sakhi", "Kannada", 2004) == [
        ("Sakhi (2004 Kannada film)", "year_language"), ("Sakhi (2004 film)", "year"),
        ("Sakhi (Kannada film)", "language"), ("Sakhi (film)", "film"), ("Sakhi", "plain")]
    assert ("Anuradha (Oriya film)", "language") in lists.candidate_titles("Anuradha", "Odia", None)


def test_accept_title_match():
    accept = lists.accept_title_match
    assert accept("year", set(), set(), (2004, 2004), "Kannada")                # the name carries the year
    assert not accept("year", {2004}, {"Tamil"}, (2004, 2004), "Kannada")       # but another language
    assert accept("plain", {1996}, {"Tamil"}, (1995, 1995), "Tamil")            # one year off is allowed
    assert not accept("plain", {2006}, {"Telugu"}, (1953, 1953), "Telugu")      # same title, later remake
    assert not accept("plain", set(), {"Telugu"}, (1953, 1953), "Telugu")       # no year: not enough
    assert accept("plain", {1990, 1953}, {"Telugu"}, (1953, 1953), "Telugu")    # any stated year may fit
    assert accept("film", {1990}, {"Hindi"}, None, "Hindi")                     # undated list: language decides
    assert not accept("film", {1990}, set(), None, "Hindi")                     # undated list, language unknown
    assert not accept("film", {1990}, {"Tamil"}, None, None)                    # undated list of no language
    assert accept("language", set(), {"Bangla"}, (1970, 1979), "Bengali")
    assert not accept("language", {1995}, {"Bangla"}, (1970, 1979), "Bengali")
    assert accept("plain", {2010}, {"Oriya"}, (2010, 2010), "Odia")             # the article's own spelling


def test_article_evidence():
    wikitext = ("... [[Category:2024 films]] [[Category:2020s Kannada-language films]]"
                "[[Category:Indian drama films]] [[Category:Films shot in Mysore|X]]")
    assert lists.article_evidence(wikitext) == ({2024}, {"Kannada"})
    assert lists.article_evidence("no categories") == (set(), set())


def test_is_mixed_list():
    assert lists.is_mixed_list(177, 42)          # mostly Pakistani films
    assert lists.is_mixed_list(9, 32)            # a fifth are foreign
    assert not lists.is_mixed_list(1, 3)         # one stray foreign film proves nothing
    assert not lists.is_mixed_list(5, 135)       # a few among many
