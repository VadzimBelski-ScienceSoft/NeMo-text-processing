import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.ar_ae.graph_utils import NEMO_NOT_SPACE, NEMO_SIGMA, GraphFst


class ElectronicFst(GraphFst):
    """Classifier for electronic strings (emails, URLs).

    For Emirati TN we keep these as deterministic passthrough (verbalizer returns the same string),
    but classifying them separately makes it easier to later add spoken-form expansions.

    Examples:
        foo@bar.com -> electronic { value: "foo@bar.com" }
        https://example.com/a -> electronic { value: "https://example.com/a" }
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="electronic", kind="classify", deterministic=deterministic)

        token = pynini.closure(NEMO_NOT_SPACE, 1)

        has_at = pynini.compose(NEMO_SIGMA + pynini.accep("@") + NEMO_SIGMA, token)
        has_scheme = pynini.compose(
            NEMO_SIGMA + (pynini.accep("http://") | pynini.accep("https://") | pynini.accep("www.")) + NEMO_SIGMA,
            token,
        )

        graph = has_at | has_scheme
        graph = pynutil.insert('value: "') + graph + pynutil.insert('"')

        self.fst = self.add_tokens(graph).optimize()
