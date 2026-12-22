from engine.data import CharTokenizer

TEXT = "hello world, hello engine"


def test_encode_then_decode_gives_the_same_text():
    tokenizer = CharTokenizer(TEXT)
    assert tokenizer.decode(tokenizer.encode(TEXT)) == TEXT


def test_every_character_gets_one_id():
    assert CharTokenizer(TEXT).vocab_size == len(set(TEXT))
