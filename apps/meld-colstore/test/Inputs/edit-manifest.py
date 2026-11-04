# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Spoils one column of a store's manifest, for a test of what reading it
# turns away: `shorten` makes its first channel one byte long, and `retype`
# says it holds int16, narrower than the scheme stores.

import json
import sys

path, column, edit = sys.argv[1:]
with open(path) as file:
    manifest = json.load(file)

stored = next(entry for entry in manifest["columns"] if entry["name"] == column)
if edit == "shorten":
    stored["channels"][0]["bytes"] = 1
elif edit == "retype":
    stored["type"] = "int16"
else:
    sys.exit(f"no edit '{edit}'")

with open(path, "w") as file:
    json.dump(manifest, file, indent=2)
