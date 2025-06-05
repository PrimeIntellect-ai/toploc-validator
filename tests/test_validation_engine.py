# fmt: off
import pytest
from toploc import ProofPoly
from toplocvalidator.batch_processing.validation_engine import ValidationEngine
from toplocvalidator.file_processing import InferenceEntry
from toplocvalidator.validation_server import ValidationStatus

# NOTE: We arent checking the prefill for now so the prefill proofs are commented out
# The reason is that prefix caching makes prefill hidden states inconsistent

@pytest.fixture(scope="module")
def validation_engine() -> ValidationEngine:
    return ValidationEngine("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")


@pytest.mark.asyncio
async def test_validate_entry_success(validation_engine: ValidationEngine) -> None:
    entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # ProofPoly.from_base64('/9lP0QbSMluBqOHYwfQp04Ov5ocV7cTTCbD9QLMUZLaqsdRCu9/Lg2o4skpnJE7+J6QitDrgL65dmESVt+d3gKv3x5zq4mBWEGhz6dV+OqtPxMMbAgoW6HWTn9IMpOF+LUkj17k3Y9B5BhB7axLqbDqOmdY9juINoXYHzITFNT7DKsUwfLOoOuqpaBYQcI3rqVHYwv+YaTSfej5bepb74UH3aKlkU/FmKAoX8K/V1EQ81N1WG7rooQihRaXqfUiG6QGfAqnKWj2TjIqdK+WmXVbiClECKd0yzI28I9MA5lvv2ehNXlGV+UfChPrfhcQjbF7Q/SHmfauAOrhn7wfQLj/t'),
            ProofPoly.from_base64("/9kyDZA51DtxYutMrMdtnCSOax/2bynvrogYUiFlXD4gJAgQ0LWlkfNuK9N44Ta3NrX1bsJRkFVxZtGWVq/NsT656GBlFRFlHj/4v/miUGrPHibLqQFKfVbNTZxZcMSCCXpNYNco/boniybl2bOl2KTRN2NPgTcrr1ayOlx99Wb4JYsc3n4+iBqF7znlbcRXvBE1/ZCQYgdtL28x9L6J+ZmNMtAgEbi+lXR9Y1fCfcE+OPB6ZWmxBdiF3Vc7FSlxRLm6BOqowoNQU4qeMJ6uVn7vhOeW0J05sumSLmFB4GWcIyFN9OPNIC5SdUxqrHZn32m15B50UL+ehgD3NXv5wqg+"),
            ProofPoly.from_base64("/9kmAAebkLa3vmwkeML5IOW/S7pN/2N3TYcJCxJ0Qt+KwU4bXLQyed1VJ+4zLwKeEoZRTWshEpY6H3+zPoUVQVi8YkIgr5TaA/Y67sGcHbYXYVY698aN4/KevlUwkwqDmQigCj/Cz6ai+dekKaszGDths4irOmJMsHi/lSMTjAtIafbuWeLzDHt+aGHn0D53vsxaLAUHAiU84bHbLmSXjD/hSK5pJQUaB8rcjsuU/3F8TgE7c4N6icDCG5HxaBlfXS3JJvZfy9AfoNWUkjq6sgeEPav4PL4ZVTMpyKlszxF6XQWME/aRGaY/Gl7BYBLXAGf4ENXlb6+3gY9/ea59aY5z"),
            ProofPoly.from_base64("/9lR7WTp75g76BVvIIhQa64DV4USnzTjsWh0D2Zg9obusxeIvj3g78v/n6ronuqaue6HC8AWw6Mt7MXnewMWTN/9bTDCjPJQpUEnpPVFESu6TuF43xLgOjyvdvfTL+r16B/s19iANAISNhy5LeX8U/mh+lPeu49kd5wIOQ0rfSNd+IUJVbaudOiJOn5OMHRRl79VOQnToO2xpfFv16Xh/wqlklp78iw2UFu1HteR7q+oVurPuqmvzR9cJHyeBATnP1UEMMJUjuhBXzNqsvFtQzuMWugAHXn0S6PCNobq7qjpbwwS2ZXNacNXpVJBFS0rddBzvzrx32HjFAIgnAdw2Kqq"),
            ProofPoly.from_base64("/9m5zf10wiRKheertFfTu/RC0lbtt5U5ZgIYqVmyfZqMMM2U7/TnV8H/ByOwVa+jqFqPuktxuRlEgK13YxE4H6avrU9bQJteqLqpDtNqrNP6mlsE592R52teegPg0YB8JPA6W1e4tTpBWZxl83wq13ACuk/ceG4n5bkyucJccUJOAKG0PyWd1RFu0CSkiDHsbXZYdjaIHjhq1eRqiMxlGVPJAL0cdDAzaGHYZnxlkHO3WDwckO4fd+a6n3FqgZ4OF+iMmrtGLFQ2zasyzR1O9cGqcuUojW5FL8uLV08SS3vmT8kxHao/l5txwa3msVPz3WO7mlIwshfCSUXhQfe+AfLD"),
        ],
    )

    status, message = await validation_engine.validate_entries([entry, entry])
    assert message is None
    assert status == ValidationStatus.ACCEPTED

    # The output_ids here is (32 * 2) + 1
    # There should only be 2 proofs because the last token produces no hidden states
    entry = InferenceEntry(
        prompt_ids=[151646, 4340, 646, 5312, 4862, 8760, 5203, 1075, 38280, 11, 2021, 72583, 11, 476, 4680, 34969, 388, 30],
        output_ids=[81917, 697, 4226, 304, 7716, 382, 40, 1414, 429, 5312, 4862, 646, 1492, 1936, 8170, 323, 48186, 11, 714, 358, 1184, 311, 4078, 19117, 13, 3555, 525, 279, 3151, 7567, 30, 2585, 646, 1493, 7567, 14683, 1119, 279, 4303, 11, 23380, 11, 476, 4680, 51903, 2266, 1939, 13394, 11, 358, 1366, 311, 1281, 2704, 358, 3535, 279, 6672, 1948, 5312, 4862, 323, 23628, 4862, 13],
        proofs=[
            # ProofPoly.from_base64('/9kv3QK0E2SNwDYCVw25SgiloLbi7B5iOOqtiCd9HQtrZivf7nSh74JYuUWprHvjNs9ss6r+0J+IboCdzirb89LiCrj6A6ezCxDp2CFU0UBzOQamvBg3SYM9uqjJ4AP5PYBvAAqgCeC70VAwCRZN2Ubu3RyvAItzEnIVzGVd+Ix7pLfJTlsr2ZHoPSo21cgC26xiDIR73OpwCxL/PLdN6iXbDUVXJkjyg+hgxR/CO0+eO4WFp+6LkhxmDb7k5S8P4mEiJrkKkWycFLIzNPFu9svFJF53P7alrQo2ggpnOFalvjtJoJJcEqZ8GV882zDvZ1lQwPb3DB8jmupxY2ocG1Xc'),
            ProofPoly.from_base64("/9nMKutHh04KMPUmAnmVduvF6+V2GrVfQdsOrByfGYpc7fsubYnDPD4N29iTNUuxLprV32t+sufA3DnxGFbZteElih1gbOCFUnuXJpmfn4wFH5m4kD9lycMjIzm2sjHPVylIOXIqsO0jcZH7eFwfRO2vVlojgIuUG4iZaWWRRU/ISzai5C6+OE1tmuo7DZfaVCTVYuok6ONNasn0NnmjIvvbxk5UjNC9N/pgX6gU7wRuye+OJvmaUyNN3O4Q4xmUc+z02qGgxfHCXNKNz+l6Qrb2ae/BkJbO2Axgjk0Av3XQlgbJye1xCullGe8EdmqnEBC3/Bq3uEERjO5UwONDjmSS"),
            ProofPoly.from_base64("/9m/CGh31tNmRZr8nLzsGBmPMCPu/+jzPqDbF62aygaGkEmGY5H0j3/TlClHRSnZppRxK8SuZx/sOhSVPV8rTisIpoixNEwcGGQUX1mSUG6+S8T8BN56Y6dhWaMq/RQ6H1O5Wtd4a0NrUVNOXzzepJr+EOAdiwrw9n2gT2VzoPHHIrJV52oA6zL2lo14J3MDum5qyrG5ep5fRiKGBHf+bRQZJ6ZeA6+AEemZSQio0KIgRuMrQsXUy+as/cNvyzAxg1QHY4/ZEmjLk3P3kaOoYVWS430rmsN9CBYe0NY+B/RlTK2VyF8y+Koi+988rS66b03TuM227QBXc6HvoxBSedfE"),
        ],
    )

    status, message = await validation_engine.validate_entries([entry, entry])
    assert message is None
    assert status == ValidationStatus.ACCEPTED

    # The output_ids here is (32 * 2) + 2
    # There should only be 3 proofs because hidden state producing tokens are 65
    entry = InferenceEntry(
        prompt_ids=[151646, 3838, 11414, 315, 279, 9237, 594, 7329, 374, 9761, 553, 53180, 30],
        output_ids=[3555, 11414, 315, 279, 9237, 594, 7329, 374, 9761, 553, 4268, 5267, 785, 9237, 374, 6509, 438, 264, 4727, 25366, 382, 5501, 10339, 697, 4226, 3019, 553, 3019, 382, 49574, 11, 358, 1035, 1075, 311, 1414, 279, 11414, 315, 279, 9237, 594, 7329, 429, 374, 9761, 553, 3015, 624, 785, 9237, 374, 6509, 438, 264, 4727, 25366, 624, 40, 1744, 358, 1414, 1246, 311, 11047, 1493],
        proofs=[
            # ProofPoly.from_base64('/9n7A/YRa53jlg0gDZ0tQc5gqM5TXFPH23YFO+b06wTRX/D6b6tBKotrmgLZzxfnvmH19Ud3Enkrgu0A8vywzTO822x2qRKbk1ikrXfYFxDiyBa4xn+q4TH1CDo7w9at1Xa/TET39Gs9HaWfHiTt+Y5tOYI4J1t/S23sIiRHQMTrEzwD892M/LODeDhypQsZDcb31cASui8nFzkBaMx6az9EV/FVt+WJkVR4auiKdIEMK6fsV9/HGZHXiYX75a8wIsWPnc/JCfFQMlDfmFObOK4CQezXzQG1ptaDmyHsklhq9FxgVPx5EE1nIBEPIS9g2rzmzGnBGrX25Am6JaAQsuZQ'),
            ProofPoly.from_base64("/9kU+eFdhHBuQqGNzmmfSvktJ4Pp8wdJgd61wS1eb+EHe8vOnamGyKO6utARLLx/KInC/s9OC5MWw7pIkJKsKwuUSU6YIz6BAdsDOVXF6r62gW+ZxlAuJrAoKVmQwPcgQxfnXviw89/sGmYjKFcXLQEMpc3iG3MY5AujW8ma9EFibwqyTOAC67juyTQ9B44G/4erGT+L7eQqbM2Jva0dbVHupxbYmiquIoJG6+41AslEb43LECnYujtFyUZU93i2AmKJzSLb9eTTi/Fu1OIM1LoLd00isFFyv8AGnFRsXRPlbTZlVYqf3gNUFfP09WcP+bdwMHTnN7oGPDiIWT36bLP6"),
            ProofPoly.from_base64("/9mwzkLyWW2ZC/UkMwsx/wiAxCxt6k8GeHHPI2EzqM7Z9JVtcGPIt+lYtwmBXmIRvqQpvsjXVk1X2gPt4SIIebRrM6IdTczKqiK6d+Hd8/00EEQTo5lLj9htzonleWHW7TjokGDobJKhHg85qZjrkGEFJ799k6kfOK+YtplZFUbsikzIYtRPsv2CC2vtbSw/WzuRbkNtZOSQTZg1Z7QB/ljPkTOcZWe4Nw9bIuQMJ6OBg2vOBmvN1bwQskjKxoYN5ATUhyIQw08yxxjP/sskLPN7IxZHHH1PpWZ8HWx1Dj6TzSj22mvfGcm6/n0UHGFRDxfko6xF5M03ceI+ai4wkSyj"),
            ProofPoly.from_base64("/9ml4/DqKnIzMmWs6PGOkzs8YLg5GsyUuDIvSQ6pdKf1lrE656hmcMe76O1hkc63h2ANpZqJBJnbR72hDV4bw1olkamXm+W4NQiDvv7XA8Re3VHKFm8saESTT4vFq9q+Mm2UrW+gg48qRy9zkCLLQKYbN75/+p89bVqn0igT4DUm+N0Z3cOOidky5Aqcl462VEN1AjUmy6EZdMgjZyacmKR02hklShlkR8MFU7E+xuKetIlb7cQpCzB5/X3fe3e3kmwciV8os/zUS/3oPMqlbuixf7adYcwecePF0BD5YtvUIKTZe8mZIpweBxKKeu9oj1Jncz1ij4EtDq4uYlghSMpW"),
        ],
    )

    status, message = await validation_engine.validate_entries([entry, entry])
    assert message is None
    assert status == ValidationStatus.ACCEPTED


@pytest.mark.asyncio
async def test_validate_entry_length_mismatch(validation_engine: ValidationEngine) -> None:
    # Create entry with incorrect number of proofs
    entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            ProofPoly.from_base64("/9lP0QbSMluBqOHYwfQp04Ov5ocV7cTTCbD9QLMUZLaqsdRCu9/Lg2o4skpnJE7+J6QitDrgL65dmESVt+d3gKv3x5zq4mBWEGhz6dV+OqtPxMMbAgoW6HWTn9IMpOF+LUkj17k3Y9B5BhB7axLqbDqOmdY9juINoXYHzITFNT7DKsUwfLOoOuqpaBYQcI3rqVHYwv+YaTSfej5bepb74UH3aKlkU/FmKAoX8K/V1EQ81N1WG7rooQihRaXqfUiG6QGfAqnKWj2TjIqdK+WmXVbiClECKd0yzI28I9MA5lvv2ehNXlGV+UfChPrfhcQjbF7Q/SHmfauAOrhn7wfQLj/t"),
            ProofPoly.from_base64("/9kyDZA51DtxYutMrMdtnCSOax/2bynvrogYUiFlXD4gJAgQ0LWlkfNuK9N44Ta3NrX1bsJRkFVxZtGWVq/NsT656GBlFRFlHj/4v/miUGrPHibLqQFKfVbNTZxZcMSCCXpNYNco/boniybl2bOl2KTRN2NPgTcrr1ayOlx99Wb4JYsc3n4+iBqF7znlbcRXvBE1/ZCQYgdtL28x9L6J+ZmNMtAgEbi+lXR9Y1fCfcE+OPB6ZWmxBdiF3Vc7FSlxRLm6BOqowoNQU4qeMJ6uVn7vhOeW0J05sumSLmFB4GWcIyFN9OPNIC5SdUxqrHZn32m15B50UL+ehgD3NXv5wqg+"),
            ProofPoly.from_base64("/9kmAAebkLa3vmwkeML5IOW/S7pN/2N3TYcJCxJ0Qt+KwU4bXLQyed1VJ+4zLwKeEoZRTWshEpY6H3+zPoUVQVi8YkIgr5TaA/Y67sGcHbYXYVY698aN4/KevlUwkwqDmQigCj/Cz6ai+dekKaszGDths4irOmJMsHi/lSMTjAtIafbuWeLzDHt+aGHn0D53vsxaLAUHAiU84bHbLmSXjD/hSK5pJQUaB8rcjsuU/3F8TgE7c4N6icDCG5HxaBlfXS3JJvZfy9AfoNWUkjq6sgeEPav4PL4ZVTMpyKlszxF6XQWME/aRGaY/Gl7BYBLXAGf4ENXlb6+3gY9/ea59aY5z"),
            ProofPoly.from_base64("/9lR7WTp75g76BVvIIhQa64DV4USnzTjsWh0D2Zg9obusxeIvj3g78v/n6ronuqaue6HC8AWw6Mt7MXnewMWTN/9bTDCjPJQpUEnpPVFESu6TuF43xLgOjyvdvfTL+r16B/s19iANAISNhy5LeX8U/mh+lPeu49kd5wIOQ0rfSNd+IUJVbaudOiJOn5OMHRRl79VOQnToO2xpfFv16Xh/wqlklp78iw2UFu1HteR7q+oVurPuqmvzR9cJHyeBATnP1UEMMJUjuhBXzNqsvFtQzuMWugAHXn0S6PCNobq7qjpbwwS2ZXNacNXpVJBFS0rddBzvzrx32HjFAIgnAdw2Kqq"),
            ProofPoly.from_base64("/9m5zf10wiRKheertFfTu/RC0lbtt5U5ZgIYqVmyfZqMMM2U7/TnV8H/ByOwVa+jqFqPuktxuRlEgK13YxE4H6avrU9bQJteqLqpDtNqrNP6mlsE592R52teegPg0YB8JPA6W1e4tTpBWZxl83wq13ACuk/ceG4n5bkyucJccUJOAKG0PyWd1RFu0CSkiDHsbXZYdjaIHjhq1eRqiMxlGVPJAL0cdDAzaGHYZnxlkHO3WDwckO4fd+a6n3FqgZ4OF+iMmrtGLFQ2zasyzR1O9cGqcuUojW5FL8uLV08SS3vmT8kxHao/l5txwa3msVPz3WO7mlIwshfCSUXhQfe+AfLD"),
        ],
    )

    status, message = await validation_engine.validate_entries([entry, entry])
    assert message == "Output length does not match number of proofs"
    assert status == ValidationStatus.REJECTED

    entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            ProofPoly.from_base64("/9lP0QbSMluBqOHYwfQp04Ov5ocV7cTTCbD9QLMUZLaqsdRCu9/Lg2o4skpnJE7+J6QitDrgL65dmESVt+d3gKv3x5zq4mBWEGhz6dV+OqtPxMMbAgoW6HWTn9IMpOF+LUkj17k3Y9B5BhB7axLqbDqOmdY9juINoXYHzITFNT7DKsUwfLOoOuqpaBYQcI3rqVHYwv+YaTSfej5bepb74UH3aKlkU/FmKAoX8K/V1EQ81N1WG7rooQihRaXqfUiG6QGfAqnKWj2TjIqdK+WmXVbiClECKd0yzI28I9MA5lvv2ehNXlGV+UfChPrfhcQjbF7Q/SHmfauAOrhn7wfQLj/t"),
            ProofPoly.from_base64("/9lR7WTp75g76BVvIIhQa64DV4USnzTjsWh0D2Zg9obusxeIvj3g78v/n6ronuqaue6HC8AWw6Mt7MXnewMWTN/9bTDCjPJQpUEnpPVFESu6TuF43xLgOjyvdvfTL+r16B/s19iANAISNhy5LeX8U/mh+lPeu49kd5wIOQ0rfSNd+IUJVbaudOiJOn5OMHRRl79VOQnToO2xpfFv16Xh/wqlklp78iw2UFu1HteR7q+oVurPuqmvzR9cJHyeBATnP1UEMMJUjuhBXzNqsvFtQzuMWugAHXn0S6PCNobq7qjpbwwS2ZXNacNXpVJBFS0rddBzvzrx32HjFAIgnAdw2Kqq"),
            ProofPoly.from_base64("/9m5zf10wiRKheertFfTu/RC0lbtt5U5ZgIYqVmyfZqMMM2U7/TnV8H/ByOwVa+jqFqPuktxuRlEgK13YxE4H6avrU9bQJteqLqpDtNqrNP6mlsE592R52teegPg0YB8JPA6W1e4tTpBWZxl83wq13ACuk/ceG4n5bkyucJccUJOAKG0PyWd1RFu0CSkiDHsbXZYdjaIHjhq1eRqiMxlGVPJAL0cdDAzaGHYZnxlkHO3WDwckO4fd+a6n3FqgZ4OF+iMmrtGLFQ2zasyzR1O9cGqcuUojW5FL8uLV08SS3vmT8kxHao/l5txwa3msVPz3WO7mlIwshfCSUXhQfe+AfLD"),
        ],
    )

    status, message = await validation_engine.validate_entries([entry, entry])
    assert message == "Output length does not match number of proofs"
    assert status == ValidationStatus.REJECTED

    entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[],
    )

    status, message = await validation_engine.validate_entries([entry, entry])
    assert message == "Output length does not match number of proofs"
    assert status == ValidationStatus.REJECTED


@pytest.mark.asyncio
async def test_validate_entry_exp_intersection_failure(
    validation_engine: ValidationEngine,
) -> None:
    entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # ProofPoly.from_base64('/9lP0QbSMluBqOHYwfQp04Ov5ocV7cTTCbD9QLMUZLaqsdRCu9/Lg2o4skpnJE7+J6QitDrgL65dmESVt+d3gKv3x5zq4mBWEGhz6dV+OqtPxMMbAgoW6HWTn9IMpOF+LUkj17k3Y9B5BhB7axLqbDqOmdY9juINoXYHzITFNT7DKsUwfLOoOuqpaBYQcI3rqVHYwv+YaTSfej5bepb74UH3aKlkU/FmKAoX8K/V1EQ81N1WG7rooQihRaXqfUiG6QGfAqnKWj2TjIqdK+WmXVbiClECKd0yzI28I9MA5lvv2ehNXlGV+UfChPrfhcQjbF7Q/SHmfauAOrhn7wfQLj/t'),
            ProofPoly.from_base64("/9kyDZA51DtxYutMrMdtnCSOax/2bynvrogYUiFlXD4gJAgQ0LWlkfNuK9N44Ta3NrX1bsJRkFVxZtGWVq/NsT656GBlFRFlHj/4v/miUGrPHibLqQFKfVbNTZxZcMSCCXpNYNco/boniybl2bOl2KTRN2NPgTcrr1ayOlx99Wb4JYsc3n4+iBqF7znlbcRXvBE1/ZCQYgdtL28x9L6J+ZmNMtAgEbi+lXR9Y1fCfcE+OPB6ZWmxBdiF3Vc7FSlxRLm6BOqowoNQU4qeMJ6uVn7vhOeW0J05sumSLmFB4GWcIyFN9OPNIC5SdUxqrHZn32m15B50UL+ehgD3NXv5wqg+"),
            ProofPoly.from_base64("/9kmAAebkLa3vmwkeML5IOW/S7pN/2N3TYcJCxJ0Qt+KwU4bXLQyed1VJ+4zLwKeEoZRTWshEpY6H3+zPoUVQVi8YkIgr5TaA/Y67sGcHbYXYVY698aN4/KevlUwkwqDmQigCj/Cz6ai+dekKaszGDths4irOmJMsHi/lSMTjAtIafbuWeLzDHt+aGHn0D53vsxaLAUHAiU84bHbLmSXjD/hSK5pJQUaB8rcjsuU/3F8TgE7c4N6icDCG5HxaBlfXS3JJvZfy9AfoNWUkjq6sgeEPav4PL4ZVTMpyKlszxF6XQWME/aRGaY/Gl7BYBLXAGf4ENXlb6+3gY9/ea59aY5z"),
            ProofPoly.from_base64("/9m5zf10wiRKheertFfTu/RC0lbtt5U5ZgIYqVmyfZqMMM2U7/TnV8H/ByOwVa+jqFqPuktxuRlEgK13YxE4H6avrU9bQJteqLqpDtNqrNP6mlsE592R52teegPg0YB8JPA6W1e4tTpBWZxl83wq13ACuk/ceG4n5bkyucJccUJOAKG0PyWd1RFu0CSkiDHsbXZYdjaIHjhq1eRqiMxlGVPJAL0cdDAzaGHYZnxlkHO3WDwckO4fd+a6n3FqgZ4OF+iMmrtGLFQ2zasyzR1O9cGqcuUojW5FL8uLV08SS3vmT8kxHao/l5txwa3msVPz3WO7mlIwshfCSUXhQfe+AfLD"),
            ProofPoly.from_base64("/9lR7WTp75g76BVvIIhQa64DV4USnzTjsWh0D2Zg9obusxeIvj3g78v/n6ronuqaue6HC8AWw6Mt7MXnewMWTN/9bTDCjPJQpUEnpPVFESu6TuF43xLgOjyvdvfTL+r16B/s19iANAISNhy5LeX8U/mh+lPeu49kd5wIOQ0rfSNd+IUJVbaudOiJOn5OMHRRl79VOQnToO2xpfFv16Xh/wqlklp78iw2UFu1HteR7q+oVurPuqmvzR9cJHyeBATnP1UEMMJUjuhBXzNqsvFtQzuMWugAHXn0S6PCNobq7qjpbwwS2ZXNacNXpVJBFS0rddBzvzrx32HjFAIgnAdw2Kqq"),
        ],
    )

    status, message = await validation_engine.validate_entries([entry, entry])
    assert "Exp mismatch above" in message
    assert status == ValidationStatus.REJECTED

@pytest.mark.asyncio
async def test_crashed_validation(
    validation_engine: ValidationEngine,
) -> None:
    entry = InferenceEntry(
        prompt_ids=["Meow", 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # ProofPoly.from_base64('/9lP0QbSMluBqOHYwfQp04Ov5ocV7cTTCbD9QLMUZLaqsdRCu9/Lg2o4skpnJE7+J6QitDrgL65dmESVt+d3gKv3x5zq4mBWEGhz6dV+OqtPxMMbAgoW6HWTn9IMpOF+LUkj17k3Y9B5BhB7axLqbDqOmdY9juINoXYHzITFNT7DKsUwfLOoOuqpaBYQcI3rqVHYwv+YaTSfej5bepb74UH3aKlkU/FmKAoX8K/V1EQ81N1WG7rooQihRaXqfUiG6QGfAqnKWj2TjIqdK+WmXVbiClECKd0yzI28I9MA5lvv2ehNXlGV+UfChPrfhcQjbF7Q/SHmfauAOrhn7wfQLj/t'),
            ProofPoly.from_base64("/9kyDZA51DtxYutMrMdtnCSOax/2bynvrogYUiFlXD4gJAgQ0LWlkfNuK9N44Ta3NrX1bsJRkFVxZtGWVq/NsT656GBlFRFlHj/4v/miUGrPHibLqQFKfVbNTZxZcMSCCXpNYNco/boniybl2bOl2KTRN2NPgTcrr1ayOlx99Wb4JYsc3n4+iBqF7znlbcRXvBE1/ZCQYgdtL28x9L6J+ZmNMtAgEbi+lXR9Y1fCfcE+OPB6ZWmxBdiF3Vc7FSlxRLm6BOqowoNQU4qeMJ6uVn7vhOeW0J05sumSLmFB4GWcIyFN9OPNIC5SdUxqrHZn32m15B50UL+ehgD3NXv5wqg+"),
            ProofPoly.from_base64("/9kmAAebkLa3vmwkeML5IOW/S7pN/2N3TYcJCxJ0Qt+KwU4bXLQyed1VJ+4zLwKeEoZRTWshEpY6H3+zPoUVQVi8YkIgr5TaA/Y67sGcHbYXYVY698aN4/KevlUwkwqDmQigCj/Cz6ai+dekKaszGDths4irOmJMsHi/lSMTjAtIafbuWeLzDHt+aGHn0D53vsxaLAUHAiU84bHbLmSXjD/hSK5pJQUaB8rcjsuU/3F8TgE7c4N6icDCG5HxaBlfXS3JJvZfy9AfoNWUkjq6sgeEPav4PL4ZVTMpyKlszxF6XQWME/aRGaY/Gl7BYBLXAGf4ENXlb6+3gY9/ea59aY5z"),
            ProofPoly.from_base64("/9m5zf10wiRKheertFfTu/RC0lbtt5U5ZgIYqVmyfZqMMM2U7/TnV8H/ByOwVa+jqFqPuktxuRlEgK13YxE4H6avrU9bQJteqLqpDtNqrNP6mlsE592R52teegPg0YB8JPA6W1e4tTpBWZxl83wq13ACuk/ceG4n5bkyucJccUJOAKG0PyWd1RFu0CSkiDHsbXZYdjaIHjhq1eRqiMxlGVPJAL0cdDAzaGHYZnxlkHO3WDwckO4fd+a6n3FqgZ4OF+iMmrtGLFQ2zasyzR1O9cGqcuUojW5FL8uLV08SS3vmT8kxHao/l5txwa3msVPz3WO7mlIwshfCSUXhQfe+AfLD"),
            ProofPoly.from_base64("/9lR7WTp75g76BVvIIhQa64DV4USnzTjsWh0D2Zg9obusxeIvj3g78v/n6ronuqaue6HC8AWw6Mt7MXnewMWTN/9bTDCjPJQpUEnpPVFESu6TuF43xLgOjyvdvfTL+r16B/s19iANAISNhy5LeX8U/mh+lPeu49kd5wIOQ0rfSNd+IUJVbaudOiJOn5OMHRRl79VOQnToO2xpfFv16Xh/wqlklp78iw2UFu1HteR7q+oVurPuqmvzR9cJHyeBATnP1UEMMJUjuhBXzNqsvFtQzuMWugAHXn0S6PCNobq7qjpbwwS2ZXNacNXpVJBFS0rddBzvzrx32HjFAIgnAdw2Kqq"),
        ],
    )

    status, message = await validation_engine.validate_entries([entry, entry])
    assert status == ValidationStatus.CRASHED
    assert message.startswith("Validation error")

@pytest.mark.skip(reason="This test is not implemented yet")
async def test_validate_entry_mantissa_mean_failure(
    validation_engine: ValidationEngine,
) -> None:
    pass


# Group validation tests

@pytest.mark.asyncio
async def test_validate_grouped_entries_success(validation_engine: ValidationEngine) -> None:
    """Test successful validation of grouped entries with intermediate stages."""
    # Main entries (final stage)
    main_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # TODO: Replace with correct proofs
            ProofPoly.from_base64("PLACEHOLDER_PROOF_1"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_2"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_3"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_4"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_5"),
        ],
    )
    
    # Intermediate entries (2 stages)
    stage1_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # TODO: Replace with correct proofs  
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_1"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_2"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_3"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_4"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_5"),
        ],
    )
    
    stage2_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # TODO: Replace with correct proofs
            ProofPoly.from_base64("PLACEHOLDER_STAGE2_PROOF_1"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE2_PROOF_2"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE2_PROOF_3"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE2_PROOF_4"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE2_PROOF_5"),
        ],
    )
    
    status, message, failing_stage = await validation_engine.validate_grouped_entries(
        [main_entry], [[stage1_entry], [stage2_entry]]
    )
    
    assert status == ValidationStatus.ACCEPTED
    assert message is None
    assert failing_stage is None


@pytest.mark.asyncio
async def test_validate_grouped_entries_final_stage_failure(validation_engine: ValidationEngine) -> None:
    """Test grouped validation where the final stage fails."""
    main_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # TODO: Replace with failing proofs for final stage
            ProofPoly.from_base64("FAILING_FINAL_PROOF_1"),
            ProofPoly.from_base64("FAILING_FINAL_PROOF_2"),
            ProofPoly.from_base64("FAILING_FINAL_PROOF_3"),
            ProofPoly.from_base64("FAILING_FINAL_PROOF_4"),
            ProofPoly.from_base64("FAILING_FINAL_PROOF_5"),
        ],
    )
    
    # Intermediate stages should pass
    stage1_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # TODO: Replace with passing proofs
            ProofPoly.from_base64("PASSING_STAGE1_PROOF_1"),
            ProofPoly.from_base64("PASSING_STAGE1_PROOF_2"),
            ProofPoly.from_base64("PASSING_STAGE1_PROOF_3"),
            ProofPoly.from_base64("PASSING_STAGE1_PROOF_4"),
            ProofPoly.from_base64("PASSING_STAGE1_PROOF_5"),
        ],
    )
    
    status, message, failing_stage = await validation_engine.validate_grouped_entries(
        [main_entry], [[stage1_entry]]
    )
    
    assert status == ValidationStatus.REJECTED
    assert message is not None
    assert "[Final]" in message  # Should indicate final stage failure
    assert failing_stage == 1  # len(intermediate_entries) = 1, so final stage index


@pytest.mark.asyncio
async def test_validate_grouped_entries_intermediate_stage_failure(validation_engine: ValidationEngine) -> None:
    """Test grouped validation where an intermediate stage fails."""
    main_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # TODO: Replace with failing proofs for final stage  
            ProofPoly.from_base64("FAILING_FINAL_PROOF_1"),
            ProofPoly.from_base64("FAILING_FINAL_PROOF_2"),
            ProofPoly.from_base64("FAILING_FINAL_PROOF_3"),
            ProofPoly.from_base64("FAILING_FINAL_PROOF_4"),
            ProofPoly.from_base64("FAILING_FINAL_PROOF_5"),
        ],
    )
    
    # First intermediate stage fails
    failing_stage1_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # TODO: Replace with failing proofs for stage 1
            ProofPoly.from_base64("FAILING_STAGE1_PROOF_1"),
            ProofPoly.from_base64("FAILING_STAGE1_PROOF_2"),
            ProofPoly.from_base64("FAILING_STAGE1_PROOF_3"),
            ProofPoly.from_base64("FAILING_STAGE1_PROOF_4"),
            ProofPoly.from_base64("FAILING_STAGE1_PROOF_5"),
        ],
    )
    
    # Second intermediate stage passes
    passing_stage2_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # TODO: Replace with passing proofs for stage 2
            ProofPoly.from_base64("PASSING_STAGE2_PROOF_1"),
            ProofPoly.from_base64("PASSING_STAGE2_PROOF_2"),
            ProofPoly.from_base64("PASSING_STAGE2_PROOF_3"),
            ProofPoly.from_base64("PASSING_STAGE2_PROOF_4"),
            ProofPoly.from_base64("PASSING_STAGE2_PROOF_5"),
        ],
    )
    
    status, message, failing_stage = await validation_engine.validate_grouped_entries(
        [main_entry], [[failing_stage1_entry], [passing_stage2_entry]]
    )
    
    assert status == ValidationStatus.REJECTED
    assert message is not None
    assert "[Intermediate-0]" in message  # Should indicate first intermediate stage failure
    assert failing_stage == 0  # First intermediate stage failed


@pytest.mark.asyncio
async def test_validate_grouped_entries_empty_intermediate(validation_engine: ValidationEngine) -> None:
    """Test grouped validation with no intermediate entries (should behave like regular validation)."""
    main_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # TODO: Replace with correct proofs
            ProofPoly.from_base64("PLACEHOLDER_PROOF_1"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_2"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_3"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_4"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_5"),
        ],
    )
    
    status, message, failing_stage = await validation_engine.validate_grouped_entries(
        [main_entry], []
    )
    
    assert status == ValidationStatus.ACCEPTED
    assert message is None
    assert failing_stage is None


@pytest.mark.asyncio
async def test_validate_grouped_entries_length_mismatch(validation_engine: ValidationEngine) -> None:
    """Test grouped validation with length mismatch in main entries."""
    main_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[  # Wrong number of proofs
            ProofPoly.from_base64("WRONG_COUNT_PROOF_1"),
        ],
    )
    
    stage1_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_1"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_2"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_3"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_4"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_5"),
        ],
    )
    
    status, message, failing_stage = await validation_engine.validate_grouped_entries(
        [main_entry], [[stage1_entry]]
    )
    
    assert status == ValidationStatus.REJECTED
    assert message == "Output length does not match number of proofs"
    assert failing_stage is None  # Length mismatch doesn't have a specific failing stage


@pytest.mark.asyncio
async def test_validate_grouped_entries_multiple_stages(validation_engine: ValidationEngine) -> None:
    """Test grouped validation with multiple intermediate stages."""
    main_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            # TODO: Replace with correct proofs
            ProofPoly.from_base64("PLACEHOLDER_FINAL_PROOF_1"),
            ProofPoly.from_base64("PLACEHOLDER_FINAL_PROOF_2"),
            ProofPoly.from_base64("PLACEHOLDER_FINAL_PROOF_3"),
            ProofPoly.from_base64("PLACEHOLDER_FINAL_PROOF_4"),
            ProofPoly.from_base64("PLACEHOLDER_FINAL_PROOF_5"),
        ],
    )
    
    # Create 3 intermediate stages
    intermediate_entries = []
    for stage_idx in range(3):
        stage_entry = InferenceEntry(
            prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
            output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
            proofs=[
                # TODO: Replace with correct proofs for each stage
                ProofPoly.from_base64(f"PLACEHOLDER_STAGE{stage_idx}_PROOF_1"),
                ProofPoly.from_base64(f"PLACEHOLDER_STAGE{stage_idx}_PROOF_2"),
                ProofPoly.from_base64(f"PLACEHOLDER_STAGE{stage_idx}_PROOF_3"),
                ProofPoly.from_base64(f"PLACEHOLDER_STAGE{stage_idx}_PROOF_4"),
                ProofPoly.from_base64(f"PLACEHOLDER_STAGE{stage_idx}_PROOF_5"),
            ],
        )
        intermediate_entries.append([stage_entry])
    
    status, message, failing_stage = await validation_engine.validate_grouped_entries(
        [main_entry], intermediate_entries
    )
    
    assert status == ValidationStatus.ACCEPTED
    assert message is None
    assert failing_stage is None


@pytest.mark.asyncio
async def test_validate_grouped_entries_crashed(validation_engine: ValidationEngine) -> None:
    """Test grouped validation with invalid data that causes a crash."""
    main_entry = InferenceEntry(
        prompt_ids=["invalid", 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],  # Invalid token
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            ProofPoly.from_base64("PLACEHOLDER_PROOF_1"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_2"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_3"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_4"),
            ProofPoly.from_base64("PLACEHOLDER_PROOF_5"),
        ],
    )
    
    stage1_entry = InferenceEntry(
        prompt_ids=[151646, 4340, 1558, 4128, 14468, 5440, 5421, 79969, 30],
        output_ids=[21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 57176, 11, 1246, 1558, 4128, 14468, 5440, 5421, 279, 3644, 2562, 4573, 30, 21806, 448, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 382, 4416, 11, 279, 1378, 4755, 525, 82316, 13, 12260, 358, 2621, 2176, 438, 825, 476, 438, 1378, 1939, 785, 1196, 374, 10161, 369, 264, 10219, 315, 279, 3476, 315, 4128, 438, 264, 10535, 5392, 3941, 15459, 11, 714, 1083, 311, 10339, 279, 5421, 315, 14468, 389, 79969, 323, 279, 3644, 2562, 4573, 382, 4416, 11, 8365],
        proofs=[
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_1"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_2"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_3"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_4"),
            ProofPoly.from_base64("PLACEHOLDER_STAGE1_PROOF_5"),
        ],
    )
    
    status, message, failing_stage = await validation_engine.validate_grouped_entries(
        [main_entry], [[stage1_entry]]
    )
    
    assert status == ValidationStatus.CRASHED
    assert message is not None
    assert message.startswith("Validation error")
    assert failing_stage is None  # Crashes don't have specific failing stages
