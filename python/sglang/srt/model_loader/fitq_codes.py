# SPDX-License-Identifier: Apache-2.0
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0, Copyright 2026 Morrowmake: the fifteen codes of FITQ 2.0 (their
# windows, multipliers, value rules, plain bits, centres and default units).
"""The constants of FITQ 2.0's codes, 0.5 to 6 bits a value.

The table of ``kernels/jit/include/sgl_kernel/quantization/fitq/fitq_codes.cuh``, which
says how a tile is read and how a matrix is packed; ``test/registered/unit/kernels/
test_fitq_codes.py`` holds the two together. A code keeps FITQ's own name; its type id is
1100 + 4 x its bits a value (ids from 1000 on are SGLang's own: no GGUF holds them).
FITQ 1.0's 2-bit code (``fitq.FITQ_2BIT``, 1020) is another code than ``fq2``.
"""

from __future__ import annotations

from typing import Dict, NamedTuple

# Of step t the entry t % 4, the first and the second set.
MULTIPLIERS = (
    (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423),
    (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37),
)
CODE_TYPE_BASE = 1100
CODE_MAGIC = 0x32515446
CODE_SIDE_BYTES = 12  # a row's share of the bytes behind the words

# How a step's products give its values (CodeRule of the header, by number).
TWO_BITS, THREE_LEVELS, NIBBLE, TWO_NIBBLES, THREE_NIBBLES, FOUR_NIBBLES = range(6)


class FitqCode(NamedTuple):
    type_id: int
    name: str
    rule: int
    values: int  # of a step
    window: int  # stream bits a step reads
    bits: int  # new stream bits a step
    plain: int  # plain bits a value
    scale: int  # q = scale * coded value + plain_scale * plain bits
    plain_scale: int
    twice_centre: int  # also the largest q a value can have
    # What FITQ's converter starts from. A matrix is read with its OWN unit, always.
    default_unit: float

    @property
    def steps(self) -> int:
        return 256 // self.values

    @property
    def coded_words(self) -> int:
        """Of a tile of 16 x 16 values: one circular stream; the plain words follow."""
        return self.steps * self.bits // 32

    @property
    def plain_words(self) -> int:
        return 8 * self.plain

    @property
    def words(self) -> int:
        return self.coded_words + self.plain_words

    @property
    def bits_per_value(self) -> float:
        return self.words / 8

    @property
    def centre(self) -> float:
        return self.twice_centre / 2

    def row_bytes(self, k: int) -> int:
        """The last dimension of a packed matrix of ``k`` columns (a multiple of 256)."""
        return k // 256 * 4 * self.words + CODE_SIDE_BYTES


FITQ_CODES: Dict[int, FitqCode] = {
    code.type_id: code
    for code in (
        FitqCode(1102, "fq0p5", TWO_BITS, 16, 32, 8, 0, 1, 0, 3, 0.752928853),
        FitqCode(1103, "fq0p75", THREE_LEVELS, 16, 32, 12, 0, 1, 0, 2, 1.28297448),
        FitqCode(1104, "fq1", NIBBLE, 8, 32, 8, 0, 1, 0, 15, 0.209554821),
        FitqCode(1105, "fq1p25", TWO_NIBBLES, 8, 32, 10, 0, 1, 0, 30, 0.149097994),
        FitqCode(1106, "fq1p5", TWO_NIBBLES, 8, 32, 12, 0, 1, 0, 30, 0.150325134),
        FitqCode(1107, "fq1p75", TWO_NIBBLES, 4, 32, 7, 0, 1, 0, 30, 0.161062643),
        FitqCode(1108, "fq2", THREE_NIBBLES, 4, 32, 8, 0, 1, 0, 45, 0.125244856),
        FitqCode(1110, "fq2p5", THREE_NIBBLES, 4, 32, 10, 0, 1, 0, 45, 0.130254656),
        FitqCode(1112, "fq3", TWO_NIBBLES, 4, 32, 8, 1, 1, 8, 38, 0.149048269),
        FitqCode(1114, "fq3p5", TWO_NIBBLES, 4, 24, 6, 2, 1, 4, 42, 0.145464778),
        FitqCode(1116, "fq4", THREE_NIBBLES, 4, 32, 8, 2, 1, 4, 57, 0.120198838),
        FitqCode(1118, "fq4p5", THREE_NIBBLES, 4, 32, 10, 2, 1, 4, 57, 0.12347699),
        FitqCode(1120, "fq5", THREE_NIBBLES, 4, 32, 8, 3, 4, 7, 229, 0.0330174901),
        FitqCode(1122, "fq5p5", THREE_NIBBLES, 4, 24, 6, 4, 3, 4, 195, 0.0385400467),
        FitqCode(1124, "fq6", FOUR_NIBBLES, 4, 32, 8, 4, 3, 4, 240, 0.0354977548),
    )
}
FITQ_CODE_IDS: Dict[str, int] = {code.name: i for i, code in FITQ_CODES.items()}
