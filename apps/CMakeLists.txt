# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Applications built on Meld. Each subdirectory here is a program that uses
# Meld's libraries and brings its own dependencies; see README.md.
#
# An application's dependencies are looked for by the application, and not
# above it, so that a build with MELD_BUILD_APPS off neither looks for them
# nor fails without them.

add_subdirectory(meld-colstore)
add_subdirectory(meld-group-range)
add_subdirectory(meld-sql)
add_subdirectory(meld-store)
add_subdirectory(meld-velox)

# After meld-sql, whose front end it serves and whose DuckDB it finds by
# the property that one sets.
add_subdirectory(meld-server)
