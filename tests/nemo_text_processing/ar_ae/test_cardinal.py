import pytest
from parameterized import parameterized

from nemo_text_processing.text_normalization.normalize import Normalizer

from tests.nemo_text_processing.utils import CACHE_DIR, parse_test_case_file


class TestCardinal:
    normalizer_ar_ae = Normalizer(
        input_case='cased', lang='ar_ae', cache_dir=CACHE_DIR, overwrite_cache=False, post_process=True
    )

    @parameterized.expand(parse_test_case_file('ar_ae/data_text_normalization/test_cases_cardinal.txt'))
    @pytest.mark.run_only_on('CPU')
    @pytest.mark.unit
    def test_norm(self, test_input, expected):
        pred = self.normalizer_ar_ae.normalize(test_input, verbose=False, punct_post_process=False)
        assert pred == expected, f"input: {test_input}"
