from pathlib import Path

from semantic_search.site import languages, link, pages, passages

PAGE = """<html><body><header><p>Navigation text that must not appear here</p></header>
<main><h1>Demos</h1><p class="lead">Six small models. Each runs in your browser.</p>
<div class="card"><span class="meta">Demo · 36 MB</span><h2>Personal data removal</h2>
<p>Names and numbers blacked out. <a href="/x">See it work →</a></p></div>
<div class="faq-list"><div><h3>Where does my data go?</h3>
<p>Nowhere, the model runs on your device.</p></div></div>
<div class="steps3"><div><span class="eyebrow">Data</span>
<span>No real personal data was used anywhere.</span></div></div>
<button>Copy the address to the clipboard now</button></main>
<footer><p>Footer text that must not appear either</p></footer></body></html>"""


def test_passages_follow_the_page_structure() -> None:
    assert passages(PAGE) == [
        ("Demos", "Six small models. Each runs in your browser."),
        ("Personal data removal", "Demo · 36 MB Names and numbers blacked out."),
        ("Where does my data go?", "Nowhere, the model runs on your device."),
        ("Data", "No real personal data was used anywhere."),
    ]


def test_link_marks_the_first_words() -> None:
    assert link("/demos/", "Nowhere, the model runs on your device.") == (
        "/demos/#:~:text=Nowhere%2C%20the%20model%20runs%20on%20your"
    )


def test_pages_of_a_language_leave_the_other_languages_out(tmp_path: Path) -> None:
    for folder in ("", "demos", "assets/fonts", "pl", "pl/demos"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    for folder in ("", "demos", "pl", "pl/demos"):
        (tmp_path / folder / "index.html").write_text("", encoding="utf-8")
    langs = languages(tmp_path)
    assert langs == {"pl"}
    assert sorted(url for url, _ in pages(tmp_path, "en", langs)) == ["/", "/demos/"]
    assert sorted(url for url, _ in pages(tmp_path, "pl", langs)) == ["/pl/", "/pl/demos/"]
