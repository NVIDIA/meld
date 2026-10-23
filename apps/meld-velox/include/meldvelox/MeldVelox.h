/*===- MeldVelox.h - Meld behind the Arrow C data interface -------*- C -*-===*\
|*                                                                            *|
|* Part of Meld, under the Apache License v2.0.                               *|
|* SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
*|
|* SPDX-License-Identifier: Apache-2.0                                        *|
|*                                                                            *|
|*===----------------------------------------------------------------------===*|
|*                                                                            *|
|* What a host engine calls to run a plan on Meld, in C and nothing else: a   *|
|* plan goes over as the text of a `meld.plan`, and rows go over and come     *|
|* back as the structs of the Arrow C data interface.                         *|
|*                                                                            *|
|* The host and this library may each be linked against an Arrow C++ of its   *|
|* own, at versions that do not agree. Nothing of either crosses here, so     *|
|* they never have to.                                                        *|
|*                                                                            *|
\*===----------------------------------------------------------------------===*/

#ifndef MELD_VELOX_MELDVELOX_H
#define MELD_VELOX_MELDVELOX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The structs as the Arrow specification writes them, under the guard it
 * gives them, so that a host which has them from its own Arrow keeps its
 * definition and they are still the same layout. */
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
  const char *format;
  const char *name;
  const char *metadata;
  int64_t flags;
  int64_t n_children;
  struct ArrowSchema **children;
  struct ArrowSchema *dictionary;
  void (*release)(struct ArrowSchema *);
  void *private_data;
};

struct ArrowArray {
  int64_t length;
  int64_t null_count;
  int64_t offset;
  int64_t n_buffers;
  int64_t n_children;
  const void **buffers;
  struct ArrowArray **children;
  struct ArrowArray *dictionary;
  void (*release)(struct ArrowArray *);
  void *private_data;
};

#endif /* ARROW_C_DATA_INTERFACE */

/* Bumped whenever a declaration below changes. A host that loads the
 * library at run time compares it with what `meld_velox_abi_version`
 * answers, and does not call anything else when they differ. */
#define MELD_VELOX_ABI_VERSION 2

uint32_t meld_velox_abi_version(void);

/* Where a run is made. A library built without a GPU target refuses a plan
 * for it, as it refuses any plan it cannot run. */
enum MeldVeloxTarget {
  /* Meld's own code, on this machine's cores. */
  MELD_VELOX_TARGET_CPU = 0,
  /* Meld's own code, compiled to PTX and run on an NVIDIA GPU. */
  MELD_VELOX_TARGET_GPU = 1,
  /* cuDF's kernels, on an NVIDIA GPU. */
  MELD_VELOX_TARGET_CUDF = 2,
};

/* How a run is to be made. */
struct MeldVeloxOptions {
  /* How many calls of a unit the input is read in, each over a share of
   * its batches. Zero is one. */
  uint32_t threads;
  /* A MeldVeloxTarget. */
  uint32_t target;
};

/* Fills `schema` with the columns the one table `plan` reads, under the
 * names and at the types the plan reads them, as a struct type the caller
 * releases. This is what a batch handed to `meld_velox_run` is to be; a
 * host that translated the plan from one of its own checks its
 * translation against it.
 *
 * Returns zero if the plan reads one table. Otherwise returns nonzero,
 * leaves `schema` untouched and points `*error` at what was wrong, for
 * `meld_velox_free` to free. */
int meld_velox_input_schema(const char *plan, size_t plan_length, struct ArrowSchema *schema,
                            char **error);

/* Compiles `plan` and runs it over no rows, which proves everything about
 * it that does not depend on what the rows hold, and leaves its code
 * compiled for the runs after.
 *
 * The plan has one root, and that root reads one table. The table's
 * columns are the ones `meld_velox_run` is to be handed, in that order.
 *
 * Returns zero if the plan can run, and fills `answer_schema`, unless it is
 * null, with the struct type every answer `meld_velox_run` gives for it
 * will be of, for the caller to release. A host compares it with what it
 * wanted the plan to answer, since the types an aggregate answers in are
 * Meld's choice and not the host's. Otherwise returns nonzero, leaves
 * `answer_schema` untouched and points `*error` at what was wrong, for
 * `meld_velox_free` to free. */
int meld_velox_check(const char *plan, size_t plan_length, const struct MeldVeloxOptions *options,
                     struct ArrowSchema *answer_schema, char **error);

/* Runs `plan` over `count` batches of the one table it reads. Every batch
 * is a struct array of the type `schema` describes, its children being the
 * table's columns in the order the plan reads them. A column is matched by
 * its place and not by its name.
 *
 * `schema` and every batch are released before this returns, whether or
 * not the run succeeded: what is still needed of their buffers is held by
 * the answer rather than by them.
 *
 * On success fills `answer_schema` and `answer` with the plan's answer as
 * one struct array, which the caller releases, and returns zero. Otherwise
 * returns nonzero, leaves both untouched and points `*error` at what was
 * wrong, for `meld_velox_free` to free. */
int meld_velox_run(const char *plan, size_t plan_length, const struct MeldVeloxOptions *options,
                   struct ArrowSchema *schema, struct ArrowArray *batches, size_t count,
                   struct ArrowSchema *answer_schema, struct ArrowArray *answer, char **error);

/* Frees what an `error` above was pointed at. */
void meld_velox_free(char *error);

#ifdef __cplusplus
}
#endif

#endif /* MELD_VELOX_MELDVELOX_H */
