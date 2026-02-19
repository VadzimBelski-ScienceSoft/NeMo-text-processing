import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.ar_ae.graph_utils import NEMO_DIGIT, NEMO_NOT_SPACE, GraphFst


class TelephoneFst(GraphFst):
    """Classifier for telephone numbers.

    Deterministic passthrough: the verbalizer emits the same string.

    Matches common phone formats containing at least 7 digits, e.g.
        +971-50-123-4567
        (050) 123 4567
        0501234567
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="telephone", kind="classify", deterministic=deterministic)

        token = pynini.closure(NEMO_NOT_SPACE, 1)

        sep = pynini.union(" ", "-", "(", ")", ".", "/").optimize()
        digit_or_sep = (NEMO_DIGIT | sep).optimize()

        # Require at least 7 digits (very loose, but deterministic and robust).
        digit_with_optional_seps = pynini.closure(sep, 0, 3) + NEMO_DIGIT
        at_least_seven_digits = digit_with_optional_seps ** 7
        phone_like = pynini.closure(digit_or_sep, 0, 10) + at_least_seven_digits + pynini.closure(digit_or_sep, 0, 20)
        phone_like = pynini.closure(pynini.accep("+"), 0, 1) + phone_like

        graph = pynini.compose(phone_like, token)
        graph = pynutil.insert('value: "') + graph + pynutil.insert('"')

        self.fst = self.add_tokens(graph).optimize()
