class CharTokenizer:
    """
    Turns text into numbers and back.

    Every distinct character in the text gets its own id:
        "hello" -> [3, 2, 4, 4, 5]  and  [3, 2, 4, 4, 5] -> "hello"
    """

    def __init__(self, text):
        self.characters = sorted(set(text))   # every distinct character, in a fixed order
        self.character_to_id = {character: i for i, character in enumerate(self.characters)}

    @property
    def vocab_size(self):
        """How many different characters there are."""
        return len(self.characters)

    def encode(self, text):
        """Text -> list of ids."""
        return [self.character_to_id[character] for character in text]

    def decode(self, ids):
        """List of ids -> text."""
        return "".join(self.characters[i] for i in ids)
