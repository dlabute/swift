/*******************************************************************************
 * This file is part of SWIFT.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 ******************************************************************************/
#ifndef SWIFT_ARRAY_H
#define SWIFT_ARRAY_H

/* A typed, contiguous growing array. Declare an array type with
 * swift_array(name, type) or swift_array_aligned(name, type, alignment).
 *
 * Synchronization is the responsibility of the caller. Growing an array
 * can move its data, so pointers to elements must not be retained across
 * operations that can grow the array. */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "error.h"
#include "memuse.h"

static inline void *swift_array_resize(const char *label, void *data,
                                       const size_t used_size,
                                       const size_t new_size,
                                       const size_t alignment) {

  /* Ordinary allocations can grow in place. */
  if (alignment <= _Alignof(max_align_t)) {
    void *new_data = swift_realloc(label, data, new_size);
    if (new_data == NULL) error("Failed to grow array '%s'.", label);
    return new_data;
  }

  /* Preserve explicit alignment when growing an aligned allocation. */
  void *new_data = NULL;
  if (swift_memalign(label, &new_data, alignment, new_size) != 0)
    error("Failed to grow aligned array '%s'.", label);

  if (used_size > 0) memcpy(new_data, data, used_size);
  if (data != NULL) swift_free(label, data);

  return new_data;
}

#define swift_array(name, type)                                                  \
  swift_array_aligned(name, type, _Alignof(type))

#define swift_array_aligned(name, type, alignment)                               \
  _Static_assert((alignment) >= _Alignof(type) &&                                \
                     ((alignment) & ((alignment) - 1)) == 0,                     \
                 "Invalid array alignment.");                                    \
                                                                                 \
  typedef struct {                                                               \
    type *data;                                                                  \
    size_t count;                                                                \
    size_t capacity;                                                             \
  } name##_t;                                                                    \
                                                                                 \
  static inline void name##_reserve(name##_t *a, const size_t capacity) {        \
    if (capacity <= a->capacity) return;                                         \
                                                                                 \
    /* Grow geometrically, without overflowing the allocation size. */           \
    const size_t limit = SIZE_MAX / sizeof(type);                                \
    if (capacity > limit) error("Array '%s' capacity overflow.", #name);         \
    size_t new_capacity =                                                        \
        a->capacity <= limit / 2 ? 2 * a->capacity : limit;                      \
    if (new_capacity < capacity) new_capacity = capacity;                        \
                                                                                 \
    a->data = swift_array_resize(#name, a->data, a->count * sizeof(type),        \
                                 new_capacity * sizeof(type), alignment);        \
    a->capacity = new_capacity;                                                  \
  }                                                                              \
                                                                                 \
  static inline void name##_init(name##_t *a, const size_t initial_capacity) {   \
    a->data = NULL;                                                              \
    a->count = 0;                                                                \
    a->capacity = 0;                                                             \
    name##_reserve(a, initial_capacity);                                         \
  }                                                                              \
                                                                                 \
  static inline type *name##_allocate(name##_t *a, const size_t count) {         \
    if (count > SIZE_MAX - a->count) error("Array '%s' count overflow.", #name); \
    name##_reserve(a, a->count + count);                                         \
    type *data = a->data != NULL ? &a->data[a->count] : NULL;                    \
    a->count += count;                                                           \
    return data;                                                                 \
  }                                                                              \
                                                                                 \
  static inline void name##_append(name##_t *a, type value) {                    \
    *name##_allocate(a, 1) = value;                                              \
  }                                                                              \
                                                                                 \
  static inline void name##_clear(name##_t *a) { a->count = 0; }                 \
                                                                                 \
  static inline void name##_destroy(name##_t *a) {                               \
    if (a->data != NULL) swift_free(#name, a->data);                             \
    a->data = NULL;                                                              \
    a->count = 0;                                                                \
    a->capacity = 0;                                                             \
  }

 /* Common scalar array types. */
swift_array(swift_int_array, int)
swift_array(swift_size_t_array, size_t)
swift_array(swift_float_array, float)
swift_array(swift_double_array, double)
swift_array(swift_int64_array, int64_t)
swift_array(swift_uint64_array, uint64_t)

#endif /* SWIFT_ARRAY_H */
