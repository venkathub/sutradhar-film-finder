from sutradhar import parse
from sutradhar import wikitext as wt


def test_plain_text_removes_markup():
    text = ("'''Devdas''' ({{trans|Devdas}}) is a 2002 [[Hindi cinema|Hindi]]-language film"
            "<ref name=a>{{cite web|url=x}}</ref> by [[Sanjay Leela Bhansali]].{{citation needed}}\n\n"
            "[[File:Poster.jpg|thumb|A [[poster]]]]It cost {{INR|50|c}}.<!-- hidden -->")
    assert wt.plain_text(text) == ("Devdas (transl. Devdas) is a 2002 Hindi-language film by Sanjay Leela Bhansali.\n\n"
                                   "It cost ₹50 crore.")


def test_nested_templates_are_resolved_inside_out():
    assert wt.plain_text("A {{small|{{nowrap|B C}}}} D {{unknown|{{also unknown}}}}E") == "A B C D E"


def test_split_sections_and_plot():
    lead, sections = wt.split_sections("Lead.\n== Plot ==\nA story.\n=== Act two ===\nMore.\n== Cast ==\n* X\n")
    assert lead == "Lead.\n"
    assert [section.heading for section in sections] == ["Plot", "Cast"]
    assert parse.find_plot(sections) == ("Plot", "A story.\n\nMore.")
    assert parse.find_plot(sections[1:]) == (None, "")


def test_infobox_fields_split_only_at_top_level():
    body = wt.find_template("x {{Infobox film\n| name = A\n| starring = {{ubl|[[B (actor)|B]]|C}}\n| music = }} y",
                            "infobox film")
    fields = wt.template_fields(body)
    assert fields == {"name": "A", "starring": "{{ubl|[[B (actor)|B]]|C}}"}


def test_split_people_handles_each_list_style():
    people = parse.split_people
    assert people("{{ubl|[[Soori (actor)|Soori]]|Vijay (dialogues)}}") == [
        parse.Person("Soori", "Soori (actor)", None), parse.Person("Vijay", None, "dialogues")]
    assert [p.name for p in people("[[A]]<br />B<br>C")] == ["A", "B", "C"]
    assert [p.name for p in people("{{plainlist|\n* [[A]]\n* B\n}}")] == ["A", "B"]
    assert [p.name for p in people("[[A, Jr.|A]], B")] == ["A", "B"]
    assert [p.name for p in people("[[Raaj Kumar]], Rehana, [[Yakub (actor)|Yakub]]")] == ["Raaj Kumar", "Rehana", "Yakub"]
    assert people("{{hlist|Broken") == []
    assert people("'''Songs:'''<br>[[Ilaiyaraaja]]") == [parse.Person("Ilaiyaraaja", "Ilaiyaraaja", None)]


def test_parse_cast():
    body = """{{Cast listing|
* [[Rajinikanth]] in a triple role as
** [[Enthiran|Dr. Vaseegaran]]
** Chitti<ref>x</ref>
* [[Savitri (actress)|Savitri Ganesh]] as Seetha
* [[Nagesh]]
* Clive Coen as Mark, Nick's attorney}}
;Cameo appearances:
* A. Kumar – Inspector
"""
    assert parse.parse_cast(body) == [
        parse.CastMember("Rajinikanth", "Rajinikanth", "Dr. Vaseegaran / Chitti"),
        parse.CastMember("Savitri Ganesh", "Savitri (actress)", "Seetha"),
        parse.CastMember("Nagesh", "Nagesh", None),
        parse.CastMember("Clive Coen", None, "Mark, Nick's attorney"),
        parse.CastMember("A. Kumar", None, "Inspector"),
    ]


def test_infobox_values():
    assert parse.runtime_minutes("138 minutes<ref>x</ref>") == 138
    assert parse.runtime_minutes("2 hours") is None
    assert parse.first_year("{{Film date|df=y|2005|3|4}}") == 2005
    assert parse.plain_list("[[Tamil language|Tamil]]<br>Telugu") == ["Tamil", "Telugu"]


def test_find_derivations():
    lead = ("'''X''' is a 2010 film. It is a remake of the [[Malayalam]] film ''[[Y (1999 film)|Y]]''. "
            "It was remade in [[Telugu language|Telugu]] as ''[[Z]]'' and in Hindi as ''[[W (film)|W]]''.")
    found = {(d.relation, d.forward, d.target, d.position) for d in parse.find_derivations(lead, "wikipedia:lead")}
    assert found == {("remake", True, "Y (1999 film)", 1), ("remake", False, "Z", 1), ("remake", False, "W (film)", 2)}


def test_parse_article_end_to_end():
    article = """{{Infobox film
| name = Seetha
| director = [[A. P. Nagarajan]]
| starring = [[Gemini Ganesan]]<br>Extra Person
| runtime = 180 minutes
| released = {{Film date|1967|6|23}}
| language = Tamil
}}
'''''Seetha''''' is a 1967 Indian film.

== Plot ==
{{No plot|date=December 2021}}

== Cast ==
* [[Gemini Ganesan]] as Ram

[[Category:1967 films]]
"""
    parsed = parse.parse_article(article)
    assert parsed["lead_text"] == "Seetha is a 1967 Indian film."
    assert (parsed["plot_heading"], parsed["plot_words"]) == ("Plot", 0)
    assert (parsed["infobox_year"], parsed["infobox_runtime_minutes"], parsed["infobox_languages"]) == (1967, 180, ["Tamil"])
    assert parsed["crew"] == [("director", parse.Person("A. P. Nagarajan", "A. P. Nagarajan", None))]
    assert [member.name for member in parsed["cast"]] == ["Gemini Ganesan"]
    assert [person.name for person in parsed["starring"]] == ["Gemini Ganesan", "Extra Person"]
    assert parsed["category_years"] == [1967]


def test_table_credits_reads_cells_relative_to_the_title():
    from sutradhar import listrows
    table = """{| class="wikitable"
! colspan="2" | Opening !! Title !! Director !! Cast !! Genre
|-
| rowspan="2" | JAN || 5 || ''[[Alpha (film)|Alpha]]'' || [[A. Director]] || X, [[Y (actor)|Y]] || [[Drama (film and television)|Drama]]
|-
| 12 || ''Beta'' || B. Director || || Action
|}"""
    rows = listrows.table_credits(table)
    assert [(row.label, [p.name for p in row.directors], [p.name for p in row.cast], row.genre) for row in rows] == [
        ("Alpha", ["A. Director"], ["X", "Y"], "Drama"), ("Beta", ["B. Director"], [], "Action")]
    assert listrows.film_key("Beta", "Tamil", 2001) == listrows.film_key("beta ", "Tamil", 2001)
    assert listrows.film_key("Beta", "Tamil", 2001) != listrows.film_key("Beta", "Tamil", 2002)


def test_cast_line_ending_in_a_footnote_template_keeps_a_clean_character():
    cast = parse.parse_cast("* [[A B]] as Pandiyan{{sfn |Ramachandran |2014 |page=36}}\n"
                            "{{plainlist|* [[C D]] as Xavier}}\n"
                            '* E F as Tamizh{{efn|Erroneously listed in the credits as "Shiva"}}')
    assert [(member.name, member.character) for member in cast] == [
        ("A B", "Pandiyan"), ("C D", "Xavier"), ("E F", "Tamizh")]


def test_a_template_holding_a_stray_brace_is_still_removed():
    text = "{{Infobox film | name = X | writer = K {dialogues} | starring = {{ubl|A|B}} }}\n'''X''' is a film."
    assert wt.plain_text(text) == "X is a film."
    assert wt.plain_text("Hello {{never closed|a\n\nNext paragraph.") == "Hello\n\nNext paragraph."


def test_dubbed_titles():
    def found(text, own=()):
        return [(dubbed.language, dubbed.title) for dubbed in parse.find_dubbed_titles(text, own)]

    assert found("It was later dubbed into Hindi as ''Vijay Meri Hai''.") == [("Hindi", "Vijay Meri Hai")]
    assert found("A [[Malayalam]]-dubbed version titled ''Eecha'' was released.") == [("Malayalam", "Eecha")]
    # The remake is not a dubbed title, whichever side of "dubbed" it is on.
    assert found("It was dubbed in [[Telugu language|Telugu]] as ''Pogaru'' and remade in Kannada as ''Minchu''."
                 ) == [("Telugu", "Pogaru")]
    assert found("It was remade in Hindi as ''Foo'' and dubbed in Tamil as ''Bar''.") == [("Tamil", "Bar")]
    assert found("It was dubbed into Tamil and Malayalam as ''Salangai Oli'' and ''Sagara'' respectively."
                 ) == [("Tamil", "Salangai Oli"), ("Malayalam", "Sagara")]
    # A voice artist, a title with no quotes, and a sentence about another film give nothing.
    assert found("* [[A B]] as Shenba (Voice dubbed by [[C D]])") == []
    assert found("It was dubbed and released in Telugu under the same name.") == []
    assert found("''Oh My Friend'' (2011) was dubbed in Tamil as ''Sridhar''.", own=("Another Film",)) == []
    assert found("''Moondram Pirai'' was dubbed into Telugu under the title ''Vasantha Kokila''.",
                 own=("Moondram Pirai",)) == [("Telugu", "Vasantha Kokila")]


def test_character_ends_at_an_unclosed_link_or_stray_braces():
    cast = parse.parse_cast("*[[Napoleon (actor)|Napoleon]] as Nallama [[List of Nayakars|\n"
                            "* Harshad as Dhanraj, a sidekick}}Members of a choir appear in the song.")
    assert [(member.name, member.character) for member in cast] == [
        ("Napoleon", "Nallama"), ("Harshad", "Dhanraj, a sidekick")]


def test_cast_lines_in_other_shapes():
    cast = parse.parse_cast("""* [[Asrani]] <small>as</small> Ganesh
* [[Champa (actress)|Gulshan Ara Akter Champa]] As Champa
* Yunus Parvez: Charlie
* Inspector Rajesh: [[Rahul Singh (actor)|Rahul Singh]]
* Music: Ilaiyaraaja
* Edith Fernandes as Mary
* Amit Sial (cameo)
* Milind Gunaji, Nimish Kathale and Vrishasen Dabholkar
* Nagesh, the hero's friend, a rich man
* Amzath Khan (voice: Gowtham) as Raja
* etc""")
    assert [(member.name, member.character) for member in cast] == [
        ("Asrani", "Ganesh"), ("Gulshan Ara Akter Champa", "Champa"), ("Yunus Parvez", "Charlie"),
        ("Rahul Singh", "Inspector Rajesh"), ("Edith Fernandes", "Mary"), ("Amit Sial", None),
        ("Milind Gunaji", None), ("Nimish Kathale", None), ("Vrishasen Dabholkar", None),
        ("Nagesh", "the hero's friend, a rich man"), ("Amzath Khan", "Raja")]
    assert cast[3].link == "Rahul Singh (actor)"


def test_remade_after_a_relative_clause_names_the_film_before_it():
    text = ("The film inspired the 1991 Telugu film [[Chitram Bhalare Vichitram]], which was remade in Kannada "
            "as [[Bombat Hendthi]]. It was remade in Hindi as [[Paying Guests]].")
    found = {d.target: d.via for d in parse.find_derivations(text, "wikipedia:lead") if not d.forward}
    assert found == {"Bombat Hendthi": "Chitram Bhalare Vichitram", "Paying Guests": None}


def test_a_statement_about_another_film_names_that_film():
    found = parse.find_derivations("A sequel titled [[Drushyam 2]], a remake of [[Drishyam 2]], was released in 2021. "
                                   "It is a remake of the Tamil film [[Vegam]] (2007) which itself was a remake of "
                                   "[[Cellular (film)|Cellular]].", "wikipedia:lead")
    assert [(d.target, d.via) for d in found if d.forward] == [
        ("Drishyam 2", "Drushyam 2"), ("Vegam", None), ("Cellular (film)", "Vegam")]


def test_a_film_named_in_a_comparison_is_not_a_remake():
    text = ("It was reported to be remade in Indonesian, the second Indian movie remade in that language "
            "after [[Drishyam]]. It was remade in Telugu as [[Degala Babji]].")
    assert [d.target for d in parse.find_derivations(text, "wikipedia:lead")] == ["Degala Babji"]


def test_a_source_is_not_taken_from_a_clause_about_the_source():
    text = ("It is a remake of [[Gol Maal]], which itself is a remake of the Bengali film Kanamachhi, "
            "of which some scenes were used in [[Ayalvasi Oru Daridravasi]].")
    found = [(d.target, d.via) for d in parse.find_derivations(text, "wikipedia:lead")]
    assert found == [("Gol Maal", None)]
