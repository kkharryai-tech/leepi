"""
Tests for the regex-based data pattern detector.
"""

import pytest
from app.features.intelligence.extractors.data_detector import DataDetector


@pytest.fixture
def detector():
    return DataDetector()


class TestPercentageDetection:
    """Tests for percentage pattern detection."""

    def test_integer_percentage(self, detector):
        result = detector.detect("Revenue grew by 15%")
        assert result["has_percentages"] is True

    def test_decimal_percentage(self, detector):
        result = detector.detect("Accuracy: 99.5%")
        assert result["has_percentages"] is True

    def test_percentage_with_space(self, detector):
        result = detector.detect("15 % increase")
        assert result["has_percentages"] is True

    def test_no_percentage(self, detector):
        result = detector.detect("The cat sat on the mat")
        assert result["has_percentages"] is False

    def test_multiple_percentages(self, detector):
        result = detector.detect("Growth was 10% in Q1 and 15% in Q2")
        assert result["has_percentages"] is True


class TestCurrencyDetection:
    """Tests for currency pattern detection."""

    def test_dollar_sign(self, detector):
        result = detector.detect("Total cost: $1,500.00")
        assert result["has_currency"] is True

    def test_euro_sign(self, detector):
        result = detector.detect("Price: \u20ac200")
        assert result["has_currency"] is True

    def test_pound_sign(self, detector):
        result = detector.detect("Cost: \u00a3350.50")
        assert result["has_currency"] is True

    def test_yen_sign(self, detector):
        result = detector.detect("Amount: \u00a510000")
        assert result["has_currency"] is True

    def test_no_currency(self, detector):
        result = detector.detect("The temperature was 72 degrees")
        assert result["has_currency"] is False

    def test_dollar_with_commas(self, detector):
        result = detector.detect("Revenue: $1,234,567.89")
        assert result["has_currency"] is True


class TestTrendDetection:
    """Tests for trend word detection."""

    def test_increased(self, detector):
        result = detector.detect("Sales increased last quarter")
        assert result["has_trends"] is True

    def test_decreased(self, detector):
        result = detector.detect("Costs decreased by 20%")
        assert result["has_trends"] is True

    def test_grew(self, detector):
        result = detector.detect("The market grew significantly")
        assert result["has_trends"] is True

    def test_declined(self, detector):
        result = detector.detect("Revenue declined year-over-year")
        assert result["has_trends"] is True

    def test_surged(self, detector):
        result = detector.detect("Stock prices surged today")
        assert result["has_trends"] is True

    def test_dropped(self, detector):
        result = detector.detect("Attendance dropped sharply")
        assert result["has_trends"] is True

    def test_plummeted(self, detector):
        result = detector.detect("Prices plummeted overnight")
        assert result["has_trends"] is True

    def test_no_trends(self, detector):
        result = detector.detect("The document describes a process")
        assert result["has_trends"] is False

    def test_case_insensitive(self, detector):
        result = detector.detect("REVENUE INCREASED DRAMATICALLY")
        assert result["has_trends"] is True


class TestComparisonDetection:
    """Tests for comparison phrase detection."""

    def test_higher_than(self, detector):
        result = detector.detect("Sales were higher than expected")
        assert result["has_comparisons"] is True

    def test_lower_than(self, detector):
        result = detector.detect("Revenue was lower than forecast")
        assert result["has_comparisons"] is True

    def test_more_than(self, detector):
        result = detector.detect("More than 500 units were sold")
        assert result["has_comparisons"] is True

    def test_less_than(self, detector):
        result = detector.detect("Less than 10% of users opted out")
        assert result["has_comparisons"] is True

    def test_compared_to(self, detector):
        result = detector.detect("Growth was strong compared to last year")
        assert result["has_comparisons"] is True

    def test_versus(self, detector):
        result = detector.detect("Revenue was $10M versus $8M last year")
        assert result["has_comparisons"] is True

    def test_greater_than(self, detector):
        result = detector.detect("Output was greater than input")
        assert result["has_comparisons"] is True

    def test_no_comparisons(self, detector):
        result = detector.detect("The system performed normally")
        assert result["has_comparisons"] is False

    def test_case_insensitive(self, detector):
        result = detector.detect("HIGHER THAN average performance")
        assert result["has_comparisons"] is True


class TestNumericalDensity:
    """Tests for numerical density calculation."""

    def test_no_numbers(self, detector):
        result = detector.detect("No numbers here at all")
        assert result["numerical_density"] == 0.0

    def test_all_numbers(self, detector):
        result = detector.detect("1 2 3 4 5")
        assert result["numerical_density"] == 1.0

    def test_mixed_content(self, detector):
        result = detector.detect("The price is 100 dollars for 5 items")
        # 2 numbers out of 8 words = 0.25
        assert result["numerical_density"] == 0.25

    def test_decimal_numbers(self, detector):
        result = detector.detect("Score: 95.5 out of 100.0")
        # 95.5, 100.0 -> numbers in text via regex: 95.5, 100.0
        density = result["numerical_density"]
        assert density > 0

    def test_empty_string(self, detector):
        result = detector.detect("")
        assert result["numerical_density"] == 0.0

    def test_density_is_rounded(self, detector):
        result = detector.detect("1 word word")
        # 1 number / 3 words = 0.3333...
        assert result["numerical_density"] == round(1 / 3, 4)


class TestFullDetection:
    """Tests for combined detection."""

    def test_financial_text(self, detector):
        text = (
            "Revenue increased by 15% to $2.5M compared to last year. "
            "Expenses decreased by 8%, resulting in higher than expected margins."
        )
        result = detector.detect(text)
        assert result["has_percentages"] is True
        assert result["has_currency"] is True
        assert result["has_trends"] is True
        assert result["has_comparisons"] is True
        assert result["numerical_density"] > 0

    def test_plain_narrative_text(self, detector):
        text = (
            "The company was founded in the early twentieth century. "
            "It has offices in New York and London."
        )
        result = detector.detect(text)
        assert result["has_percentages"] is False
        assert result["has_currency"] is False
        assert result["has_trends"] is False
        assert result["has_comparisons"] is False

    def test_return_keys(self, detector):
        result = detector.detect("test text")
        expected_keys = {
            "has_percentages",
            "has_currency",
            "has_trends",
            "has_comparisons",
            "numerical_density",
        }
        assert set(result.keys()) == expected_keys
