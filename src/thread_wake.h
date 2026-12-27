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

#ifndef SWIFT_THREAD_WAKE_H
#define SWIFT_THREAD_WAKE_H

/* A coalescing wake-up for one waiting thread and any number of signalers.
 * A signal is retained until consumed, even when the waiter has not started
 * waiting. Multiple signals before consumption coalesce into one.
 * The caller manages data synchronization and shutdown.
 *
 * Exactly one thread may call thread_wake_wait() on a given object.
 * Initialize before publishing the object; destroy it only after all users
 * have finished. No caller-supplied mutex or dynamic allocation is required.
 * Return zero on success or a positive error number.
 */

#include <errno.h>
#include <stdint.h>
#include <stdatomic.h>

#if !defined(THREAD_WAKE_PTHREAD) && !defined(THREAD_WAKE_FUTEX) && \
    !defined(THREAD_WAKE_SEMAPHORE) && !defined(THREAD_WAKE_MWAITX)
#define THREAD_WAKE_PTHREAD
#endif

#ifdef THREAD_WAKE_PTHREAD

#include <pthread.h>
#include <stdbool.h>

typedef struct {
  pthread_mutex_t mutex;
  pthread_cond_t cond;
  bool pending;
} swift_thread_wake_type;

static inline int thread_wake_init(swift_thread_wake_type *w) {
  w->pending = false;
  int rc = pthread_mutex_init(&w->mutex, NULL);
  if (rc != 0) return rc;
  rc = pthread_cond_init(&w->cond, NULL);
  if (rc != 0) pthread_mutex_destroy(&w->mutex);
  return rc;
}

static inline int thread_wake_destroy(swift_thread_wake_type *w) {
  const int rc = pthread_cond_destroy(&w->cond);
  return rc != 0 ? rc : pthread_mutex_destroy(&w->mutex);
}

static inline int thread_wake_signal(swift_thread_wake_type *w) {
  int rc = pthread_mutex_lock(&w->mutex);
  if (rc != 0) return rc;
  if (!w->pending) {
    w->pending = true;
    rc = pthread_cond_signal(&w->cond);
  }
  const int unlock_rc = pthread_mutex_unlock(&w->mutex);
  return rc != 0 ? rc : unlock_rc;
}

static inline int thread_wake_wait(swift_thread_wake_type *w) {
  int rc = pthread_mutex_lock(&w->mutex);
  if (rc != 0) return rc;
  while (!w->pending && rc == 0)
    rc = pthread_cond_wait(&w->cond, &w->mutex);
  if (rc == 0) w->pending = false;
  const int unlock_rc = pthread_mutex_unlock(&w->mutex);
  return rc != 0 ? rc : unlock_rc;
}

#elif defined(THREAD_WAKE_FUTEX)

typedef _Atomic uint32_t swift_thread_wake_type;
enum { THREAD_WAKE_IDLE = 0, THREAD_WAKE_PENDING = 1 };
#define THREAD_WAKE_WAITING UINT32_MAX

#include <stddef.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

extern long syscall(long number, ...);

_Static_assert(sizeof(swift_thread_wake_type) == 4 && _Alignof(swift_thread_wake_type) >= 4,
               "Futexes require a four-byte aligned 32-bit atomic word.");

static inline int thread_wake_init(swift_thread_wake_type *w) { atomic_init(w, THREAD_WAKE_IDLE); return 0; }
static inline int thread_wake_destroy(swift_thread_wake_type *w) { (void)w; return 0; }

static inline int thread_wake_signal(swift_thread_wake_type *w) {
  /* Publish the notification. Only a parked (or parking) waiter needs a syscall. */
  if (atomic_exchange_explicit(w, THREAD_WAKE_PENDING, memory_order_release) == THREAD_WAKE_WAITING)
    return syscall(SYS_futex, w, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0) == -1 ? errno : 0;
  return 0;
}

static inline int thread_wake_wait(swift_thread_wake_type *w) {
  /* Consume a pending notification or register as a waiter. */
  if (atomic_fetch_sub_explicit(w, 1, memory_order_acquire) == THREAD_WAKE_PENDING)
    return 0;

  while (atomic_load_explicit(w, memory_order_relaxed) == THREAD_WAKE_WAITING) {
    if (syscall(SYS_futex, w, FUTEX_WAIT_PRIVATE, THREAD_WAKE_WAITING,
                NULL, NULL, 0) == -1 && errno != EAGAIN && errno != EINTR) {
      const int rc = errno;
      uint32_t expected = THREAD_WAKE_WAITING;
      atomic_compare_exchange_strong_explicit(w, &expected, THREAD_WAKE_IDLE,
                                               memory_order_relaxed,
                                               memory_order_relaxed);
      return rc;
    }
  }

  /* Consume the notification. */
  atomic_exchange_explicit(w, THREAD_WAKE_IDLE, memory_order_acquire);
  return 0;
}

#elif defined(THREAD_WAKE_SEMAPHORE)

#include <semaphore.h>
#include <stdbool.h>

typedef struct {
  sem_t sem;
  atomic_bool pending;
} swift_thread_wake_type;

static inline int thread_wake_init(swift_thread_wake_type *w) {
  atomic_init(&w->pending, false);
  return sem_init(&w->sem, 0, 0) == 0 ? 0 : errno;
}

static inline int thread_wake_destroy(swift_thread_wake_type *w) {
  return sem_destroy(&w->sem) == 0 ? 0 : errno;
}

static inline int thread_wake_signal(swift_thread_wake_type *w) {
  if (!atomic_exchange_explicit(&w->pending, true, memory_order_release))
    return sem_post(&w->sem) == 0 ? 0 : errno;
  return 0;
}

static inline int thread_wake_wait(swift_thread_wake_type *w) {
  while (sem_wait(&w->sem) != 0)
    if (errno != EINTR) return errno;
  atomic_exchange_explicit(&w->pending, false, memory_order_acquire);
  return 0;
}

#elif defined(THREAD_WAKE_MWAITX)

#include <cpuid.h>

typedef _Atomic uint32_t swift_thread_wake_type;
enum { THREAD_WAKE_IDLE = 0, THREAD_WAKE_PENDING = 1 };

static inline int thread_wake_init(swift_thread_wake_type *w) {
  unsigned int a, b, c, d;
  if (!__get_cpuid(0x80000001u, &a, &b, &c, &d) || !(c & (1u << 29)))
    return ENOTSUP;
  atomic_init(w, THREAD_WAKE_IDLE);
  return 0;
}

static inline int thread_wake_destroy(swift_thread_wake_type *w) { (void)w; return 0; }

static inline int thread_wake_signal(swift_thread_wake_type *w) {
  atomic_store_explicit(w, THREAD_WAKE_PENDING, memory_order_release);
  return 0;
}

static inline int thread_wake_wait(swift_thread_wake_type *w) {
  while (atomic_load_explicit(w, memory_order_relaxed) != THREAD_WAKE_PENDING) {
    /* Arm the monitor and check again before suspending execution. */
    __asm__ volatile("monitorx" : : "a"(w), "c"(0u), "d"(0u) : "memory");
    if (atomic_load_explicit(w, memory_order_relaxed) != THREAD_WAKE_PENDING)
      __asm__ volatile("mwaitx" : : "a"(0u), "c"(0u), "b"(0u) : "memory");
  }

  atomic_exchange_explicit(w, THREAD_WAKE_IDLE, memory_order_acquire);
  return 0;
}

#endif /* backend */
#endif /* SWIFT_THREAD_WAKE_H */
