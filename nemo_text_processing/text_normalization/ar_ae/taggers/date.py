import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.ar_ae.graph_utils import NEMO_DIGIT, NEMO_NOT_SPACE, GraphFst


class DateFst(GraphFst):
    """Classifier for simple numeric date formats.

    Deterministic passthrough: the verbalizer emits the same string.

    Supported (examples):
        23/01/2026, 23-1-26, 2026-01-23

    Note: Month-name dates (Jan 23, 2026) are left as word passthrough for now.
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="date", kind="classify", deterministic=deterministic)

        token = pynini.closure(NEMO_NOT_SPACE, 1)

        d2 = pynini.closure(NEMO_DIGIT, 1, 2)
        y2 = pynini.closure(NEMO_DIGIT, 2, 2)
        y4 = pynini.closure(NEMO_DIGIT, 4, 4)

        sep = pynini.union("/", "-", ".").optimize()

        dmy = d2 + sep + d2 + sep + (y4 | y2)
        ymd = y4 + sep + d2 + sep + d2

        graph = pynini.compose(dmy | ymd, token)
        graph = pynutil.insert('value: "') + graph + pynutil.insert('"')

        self.fst = self.add_tokens(graph).optimize()
