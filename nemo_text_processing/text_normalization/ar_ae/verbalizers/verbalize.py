# Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from nemo_text_processing.text_normalization.ar_ae.graph_utils import GraphFst
from nemo_text_processing.text_normalization.ar_ae.taggers.cardinal import CardinalFst as CardinalTagger
from nemo_text_processing.text_normalization.ar_ae.verbalizers.cardinal import CardinalFst
from nemo_text_processing.text_normalization.ar_ae.verbalizers.date import DateFst
from nemo_text_processing.text_normalization.ar_ae.verbalizers.decimal import DecimalFst
from nemo_text_processing.text_normalization.ar_ae.verbalizers.electronic import ElectronicFst
from nemo_text_processing.text_normalization.ar_ae.verbalizers.fraction import FractionFst
from nemo_text_processing.text_normalization.ar_ae.verbalizers.measure import MeasureFst
from nemo_text_processing.text_normalization.ar_ae.verbalizers.money import MoneyFst
from nemo_text_processing.text_normalization.ar_ae.verbalizers.telephone import TelephoneFst


class VerbalizeFst(GraphFst):
    """
    Composes other verbalizer grammars.
    For deployment, this grammar will be compiled and exported to OpenFst Finite State Archive (FAR) File.
    More details to deployment at NeMo/tools/text_processing_deployment.

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="verbalize", kind="verbalize", deterministic=deterministic)
        cardinal_tagger = CardinalTagger()
        cardinal = CardinalFst()
        cardinal_graph = cardinal.fst
        date = DateFst(deterministic=deterministic)
        date_graph = date.fst
        decimal = DecimalFst()
        decimal_graph = decimal.fst
        electronic = ElectronicFst(deterministic=deterministic)
        electronic_graph = electronic.fst
        fraction = FractionFst()
        fraction_graph = fraction.fst
        money = MoneyFst()
        money_graph = money.fst
        telephone = TelephoneFst(deterministic=deterministic)
        telephone_graph = telephone.fst
        measure = MeasureFst(decimal=decimal, cardinal=cardinal, fraction=fraction, deterministic=deterministic)
        measure_graph = measure.fst

        graph = (
            cardinal_graph
            | date_graph
            | decimal_graph
            | electronic_graph
            | fraction_graph
            | money_graph
            | measure_graph
            | telephone_graph
        )
        self.fst = graph
