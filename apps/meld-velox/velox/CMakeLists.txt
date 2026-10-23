# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The half of meld-velox that is Velox's: built by Presto, inside Presto's
# build and against its Velox, and never by Meld's. It includes one header
# of Meld's, which is C, and links nothing of Meld's at all: the library is
# loaded when the server starts. See ../README.md.

add_library(presto_meld
  MeldDriverAdapter.cpp
  MeldLibrary.cpp
  MeldOperator.cpp
  MeldPlanWriter.cpp)

target_include_directories(presto_meld
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)

target_link_libraries(presto_meld velox ${FOLLY_WITH_DEPENDENCIES} ${GLOG} ${CMAKE_DL_LIBS})

# One query as a Velox task, with and without Meld: the adapter, the
# operator and the library checked against Velox's own answer, with no
# coordinator in the way.
add_executable(meld_velox_task tools/MeldVeloxTask.cpp)
target_link_libraries(meld_velox_task presto_meld velox ${FOLLY_WITH_DEPENDENCIES} ${GLOG} ${GFLAGS_LIBRARIES})
