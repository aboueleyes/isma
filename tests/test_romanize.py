from forcealign.romanize import romanize


def test_romanize_ascii_passthrough_lowercased():
    out = romanize(['Hello', 'World'])
    assert out == ['hello', 'world']


def test_romanize_arabic_returns_latin_lowercase():
    out = romanize(['الحارث'])
    assert len(out) == 1
    assert out[0]
    assert out[0] == out[0].lower()
    assert all(c.isascii() for c in out[0])


def test_romanize_empty_and_whitespace_preserved_as_empty():
    out = romanize(['', '   '])
    assert out == ['', '']


def test_romanize_preserves_order_in_mixed_list():
    out = romanize(['hello', 'الحارث', 'world'])
    assert len(out) == 3
    assert out[0] == 'hello'
    assert out[2] == 'world'
    assert out[1] != ''
