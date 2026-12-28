/*******************************************************************************
 * This file is part of SWIFT.
 * Copyright (c) 2012 Pedro Gonnet (pedro.gonnet@durham.ac.uk)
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
#ifndef SWIFT_ATOMIC_H
#define SWIFT_ATOMIC_H

/* Config parameters. */
#include <config.h>

/* Includes. */
#include "clocks.h"
#include "inline.h"
#include "minmax.h"

/* Standard includes */
#include <stdatomic.h>
#include <stdint.h>

#define atomic_add(v, i) __sync_fetch_and_add(v, i)
#define atomic_sub(v, i) __sync_fetch_and_sub(v, i)
#define atomic_or(v, i) __sync_fetch_and_or(v, i)
#define atomic_and(v, i) __sync_fetch_and_and(v, i)
#define atomic_inc(v) atomic_add(v, 1)
#define atomic_dec(v) atomic_sub(v, 1)
#define atomic_cas(v, o, n) __sync_val_compare_and_swap(v, o, n)
#define atomic_swap(v, n) __sync_lock_test_and_set(v, n)

/* The ending of each name says what other threads are guaranteed to see.
 *
 * relaxed: Nothing about other variables. Use for simple counters.
 *
 * release and acquire: Use together, to pass data from one thread to another.
 *
 *     Thread 1:  data = 42;
 *                atomic_store_release(&ready, 1);
 *
 *     Thread 2:  if (atomic_load_acquire(&ready) == 1) use(data);
 *
 *   If thread 2 sees ready == 1, it also sees data == 42.
 *
 * seq_cst: Like release and acquire, but all threads also see these
 *          operations happen in the same order. The safest and slowest. */

/* Add or subtract, and return the old value. */
#define atomic_add_relaxed(v, i) __atomic_fetch_add(v, i, __ATOMIC_RELAXED)
#define atomic_inc_relaxed(v) atomic_add_relaxed(v, 1)
#define atomic_sub_relaxed(v, i) __atomic_fetch_sub(v, i, __ATOMIC_RELAXED)
#define atomic_dec_relaxed(v) atomic_sub_relaxed(v, 1)
#define atomic_sub_acquire(v, i) __atomic_fetch_sub(v, i, __ATOMIC_ACQUIRE)
#define atomic_sub_release(v, i) __atomic_fetch_sub(v, i, __ATOMIC_RELEASE)

/* Read a value. */
#define atomic_load_relaxed(v) __atomic_load_n(v, __ATOMIC_RELAXED)
#define atomic_load_acquire(v) __atomic_load_n(v, __ATOMIC_ACQUIRE)
#define atomic_load_seq_cst(v) __atomic_load_n(v, __ATOMIC_SEQ_CST)

/* Cached atomic reads.
 *
 * Each cache belongs to one reader thread and refers to a C11 atomic
 * variable that must remain valid for the lifetime of the cache.
 * The refresh interval is in ticks (see clocks_to_ticks()).
 *
 * Cached values are hints only: they must not be used for synchronization
 * or decisions that require an authoritative atomic read. Writers continue
 * to use the original atomic variable. No memory is allocated here.
 */
#define atomic_cached_type(type)                                             \
  struct {                                                                   \
    const volatile _Atomic(type) *source;                                    \
    type value;                                                              \
    ticks last_refresh;                                                      \
    ticks interval;                                                          \
  }

/* Default refresh interval: 0.1 ms (100 microseconds), in ticks.
 * Can be overridden at build time with a value in ticks. */
#ifndef atomic_cached_refresh_interval_default
#define atomic_cached_refresh_interval_default (clocks_to_ticks(0.1))
#endif

/* Bind a thread-private cache and read its initial value.
 * A zero interval selects atomic_cached_refresh_interval_default. */
#define atomic_init_cached(c, v, i)                                          \
  do {                                                                       \
    __auto_type atomic_init_cache = (c);                                     \
    atomic_init_cache->source = (v);                                         \
    atomic_init_cache->interval = (i);                                       \
    if (atomic_init_cache->interval == 0)                                    \
      atomic_init_cache->interval = atomic_cached_refresh_interval_default;  \
    atomic_init_cache->last_refresh = getticks();                            \
    atomic_init_cache->value = atomic_load_explicit(                         \
        atomic_init_cache->source, memory_order_relaxed);                    \
  } while (0)

/* Refresh the cached value immediately and return it. */
#define atomic_refresh_cached(c)                                             \
  ({                                                                         \
    __auto_type atomic_refresh_cache = (c);                                  \
    atomic_refresh_cache->last_refresh = getticks();                         \
    atomic_refresh_cache->value = atomic_load_explicit(                      \
        atomic_refresh_cache->source, memory_order_relaxed);                 \
    atomic_refresh_cache->value;                                             \
  })

/* Return the cached value, refreshing only when its interval expires. */
#define atomic_load_cached(c)                                        \
  ({                                                                         \
    __auto_type atomic_read_cache = (c);                                     \
    const ticks atomic_read_now = getticks();                                \
    if (atomic_read_now - atomic_read_cache->last_refresh >=                 \
        atomic_read_cache->interval) {                                       \
      atomic_read_cache->last_refresh = atomic_read_now;                     \
      atomic_read_cache->value = atomic_load_explicit(                       \
          atomic_read_cache->source, memory_order_relaxed);                  \
    }                                                                        \
    atomic_read_cache->value;                                                \
  })

/* Unbind the cache. It must be initialized again before use. */
#define atomic_destroy_cached(c)                                             \
  do {                                                                       \
    __auto_type atomic_destroy_cache = (c);                                  \
    atomic_destroy_cache->source = 0;                                        \
  } while (0)

/* Write a value. */
#define atomic_store_release(v, n) __atomic_store_n(v, n, __ATOMIC_RELEASE)
#define atomic_store_seq_cst(v, n) __atomic_store_n(v, n, __ATOMIC_SEQ_CST)

/* Write a value, and return the old one. */
#define atomic_swap_acquire(v, n) __atomic_exchange_n(v, n, __ATOMIC_ACQUIRE)
#define atomic_swap_release(v, n) __atomic_exchange_n(v, n, __ATOMIC_RELEASE)

/* Full memory barrier. */
#define atomic_fence() __atomic_thread_fence(__ATOMIC_SEQ_CST)

/**
 * @brief Atomic min operation on ints.
 *
 * This is a text-book implementation based on an atomic CAS.
 *
 * @param address The address to update.
 * @param y The value to update the address with.
 */
__attribute__((always_inline)) INLINE static void atomic_min(
    volatile int *const address, const int y) {

  int *int_ptr = (int *)address;

  int test_val, old_val, new_val;
  old_val = *address;

  do {
    test_val = old_val;
    new_val = min(old_val, y);
    old_val = atomic_cas(int_ptr, test_val, new_val);
  } while (test_val != old_val);
}

/**
 * @brief Atomic min operation on floats.
 *
 * This is a text-book implementation based on an atomic CAS.
 *
 * We create a temporary union to cope with the int-only atomic CAS
 * and the floating-point min that we want.
 *
 * @param address The address to update.
 * @param y The value to update the address with.
 */
__attribute__((always_inline)) INLINE static void atomic_min_f(
    volatile float *const address, const float y) {

  int *const int_ptr = (int *)address;

  typedef union {
    float as_float;
    int as_int;
  } cast_type;

  cast_type test_val, old_val, new_val;
  old_val.as_float = *address;

  do {
    test_val.as_int = old_val.as_int;
    new_val.as_float = min(old_val.as_float, y);
    old_val.as_int = atomic_cas(int_ptr, test_val.as_int, new_val.as_int);
  } while (test_val.as_int != old_val.as_int);
}

/**
 * @brief Atomic min operation on doubles.
 *
 * This is a text-book implementation based on an atomic CAS.
 *
 * We create a temporary union to cope with the int-only atomic CAS
 * and the floating-point min that we want.
 *
 * @param address The address to update.
 * @param y The value to update the address with.
 */
__attribute__((always_inline)) INLINE static void atomic_min_d(
    volatile double *const address, const double y) {

  long long *const long_long_ptr = (long long *)address;

  typedef union {
    double as_double;
    long long as_long_long;
  } cast_type;

  cast_type test_val, old_val, new_val;
  old_val.as_double = *address;

  do {
    test_val.as_long_long = old_val.as_long_long;
    new_val.as_double = min(old_val.as_double, y);
    old_val.as_long_long =
        atomic_cas(long_long_ptr, test_val.as_long_long, new_val.as_long_long);
  } while (test_val.as_long_long != old_val.as_long_long);
}

/**
 * @brief Atomic max operation on int8_t.
 *
 * This is a text-book implementation based on an atomic CAS.
 *
 * @param address The address to update.
 * @param y The value to update the address with.
 */
__attribute__((always_inline)) INLINE static void atomic_max_c(
    volatile int8_t *const address, const int8_t y) {

  int8_t test_val, old_val, new_val;
  old_val = *address;

  do {
    test_val = old_val;
    new_val = max(old_val, y);
    old_val = atomic_cas(address, test_val, new_val);
  } while (test_val != old_val);
}

/**
 * @brief Atomic max operation on ints.
 *
 * This is a text-book implementation based on an atomic CAS.
 *
 * @param address The address to update.
 * @param y The value to update the address with.
 */
__attribute__((always_inline)) INLINE static void atomic_max(
    volatile int *const address, const int y) {

  int *int_ptr = (int *)address;

  int test_val, old_val, new_val;
  old_val = *address;

  do {
    test_val = old_val;
    new_val = max(old_val, y);
    old_val = atomic_cas(int_ptr, test_val, new_val);
  } while (test_val != old_val);
}

/**
 * @brief Atomic max operation on long long.
 *
 * This is a text-book implementation based on an atomic CAS.
 *
 * @param address The address to update.
 * @param y The value to update the address with.
 */
__attribute__((always_inline)) INLINE static void atomic_max_ll(
    volatile long long *const address, const long long y) {

  long long test_val, old_val, new_val;
  old_val = *address;

  do {
    test_val = old_val;
    new_val = max(old_val, y);
    old_val = atomic_cas(address, test_val, new_val);
  } while (test_val != old_val);
}

/**
 * @brief Atomic max operation on floats.
 *
 * This is a text-book implementation based on an atomic CAS.
 *
 * We create a temporary union to cope with the int-only atomic CAS
 * and the floating-point max that we want.
 *
 * @param address The address to update.
 * @param y The value to update the address with.
 */
__attribute__((always_inline)) INLINE static void atomic_max_f(
    volatile float *const address, const float y) {

  int *const int_ptr = (int *)address;

  typedef union {
    float as_float;
    int as_int;
  } cast_type;

  cast_type test_val, old_val, new_val;
  old_val.as_float = *address;

  do {
    test_val.as_int = old_val.as_int;
    new_val.as_float = max(old_val.as_float, y);
    old_val.as_int = atomic_cas(int_ptr, test_val.as_int, new_val.as_int);
  } while (test_val.as_int != old_val.as_int);
}

/**
 * @brief Atomic max operation on doubles.
 *
 * This is a text-book implementation based on an atomic CAS.
 *
 * We create a temporary union to cope with the int-only atomic CAS
 * and the floating-point max that we want.
 *
 * @param address The address to update.
 * @param y The value to update the address with.
 */
__attribute__((always_inline)) INLINE static void atomic_max_d(
    volatile double *const address, const double y) {

  long long *const long_long_ptr = (long long *)address;

  typedef union {
    double as_double;
    long long as_long_long;
  } cast_type;

  cast_type test_val, old_val, new_val;
  old_val.as_double = *address;

  do {
    test_val.as_long_long = old_val.as_long_long;
    new_val.as_double = max(old_val.as_double, y);
    old_val.as_long_long =
        atomic_cas(long_long_ptr, test_val.as_long_long, new_val.as_long_long);
  } while (test_val.as_long_long != old_val.as_long_long);
}

/**
 * @brief Atomic add operation on floats.
 *
 * This is a text-book implementation based on an atomic CAS.
 *
 * We create a temporary union to cope with the int-only atomic CAS
 * and the floating-point add that we want.
 *
 * @param address The address to update.
 * @param y The value to update the address with.
 */
__attribute__((always_inline)) INLINE static void atomic_add_f(
    volatile float *const address, const float y) {

  int *const int_ptr = (int *)address;

  typedef union {
    float as_float;
    int as_int;
  } cast_type;

  cast_type test_val, old_val, new_val;
  old_val.as_float = *address;

  do {
    test_val.as_int = old_val.as_int;
    new_val.as_float = old_val.as_float + y;
    old_val.as_int = atomic_cas(int_ptr, test_val.as_int, new_val.as_int);
  } while (test_val.as_int != old_val.as_int);
}

/**
 * @brief Atomic add operation on doubles.
 *
 * This is a text-book implementation based on an atomic CAS.
 *
 * We create a temporary union to cope with the int-only atomic CAS
 * and the floating-point add that we want.
 *
 * @param address The address to update.
 * @param y The value to update the address with.
 */
__attribute__((always_inline)) INLINE static void atomic_add_d(
    volatile double *const address, const double y) {

  long long *const long_long_ptr = (long long *)address;

  typedef union {
    double as_double;
    long long as_long_long;
  } cast_type;

  cast_type test_val, old_val, new_val;
  old_val.as_double = *address;

  do {
    test_val.as_long_long = old_val.as_long_long;
    new_val.as_double = old_val.as_double + y;
    old_val.as_long_long =
        atomic_cas(long_long_ptr, test_val.as_long_long, new_val.as_long_long);
  } while (test_val.as_long_long != old_val.as_long_long);
}

#endif /* SWIFT_ATOMIC_H */
