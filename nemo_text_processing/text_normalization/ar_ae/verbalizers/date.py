import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.ar_ae.graph_utils import NEMO_CHAR, NEMO_SIGMA, GraphFst, delete_space


class DateFst(GraphFst):
    """Verbalizer for dates.

    For strict Emirati TN this is passthrough: emits the original value.
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="date", kind="verbalize", deterministic=deterministic)

        chars = pynini.closure(NEMO_CHAR - " ", 1)
        value = (
            pynutil.delete("value:")
            + delete_space
            + pynutil.delete('"')
            + chars
            + pynutil.delete('"')
        )

        graph = value @ pynini.cdrewrite(pynini.cross(u"\u00a0", " "), "", "", NEMO_SIGMA)

        self.fst = self.delete_tokens(graph).optimize()
