"""Token IDs -> text, one token at a time, without ever showing half a character."""

INCOMPLETE_CHARACTER = "\ufffd"        # what a tokenizer returns for bytes that are not a whole character yet


class IncrementalDetokenizer:
    """One per request. A character such as an emoji can be spread over several tokens; decoding only the
    first gives the replacement character, so text is held back until the character is complete.

    Only the last few tokens are decoded each time (not the whole answer again). They are decoded together
    with the tokens shown just before them, because some tokenizers write a token differently at the start of
    a text (a missing space). token_ids:
        [ ........ already shown ........ | context | new, not shown yet ]
                                 context_start    shown_end           end"""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.token_ids = []
        self.context_start = 0
        self.shown_end = 0

    def add_token(self, token_id):
        """Returns the new text that is safe to show ("" if the character is not complete yet)."""
        self.token_ids.append(token_id)
        new_text = self._text_not_shown()
        if new_text.endswith(INCOMPLETE_CHARACTER):
            return ""
        self.context_start, self.shown_end = self.shown_end, len(self.token_ids)
        return new_text

    def flush(self):
        """The request is over: whatever is still held back, complete or not."""
        new_text = self._text_not_shown()
        self.context_start = self.shown_end = len(self.token_ids)
        return new_text

    def _text_not_shown(self):
        context = self._decode(self.token_ids[self.context_start:self.shown_end])
        return self._decode(self.token_ids[self.context_start:])[len(context):]

    def _decode(self, token_ids):
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)
