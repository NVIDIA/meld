# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Writes a lineitem of integer columns, the same for a given row count: price
# in cents, discount in percent, and every seventh quantity missing.

import datetime
import sys

rows = int(sys.argv[1])
state = 12345


def next_value(bound):
    global state
    state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
    return (state >> 33) % bound


print("l_quantity,l_extendedprice,l_discount,l_shipdate")
for row in range(rows):
    quantity = "" if row % 7 == 3 else str(1 + next_value(50))
    price = 90000 + next_value(10000000)
    discount = next_value(11)
    shipdate = datetime.date(1992, 1, 1) + datetime.timedelta(days=next_value(2500))
    print(f"{quantity},{price},{discount},{shipdate}")
