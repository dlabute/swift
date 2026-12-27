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
#ifndef SWIFT_QUEUE_H
#define SWIFT_QUEUE_H

/* Some standard headers. */
#include <pthread.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdint.h>

/* Includes. */
#include "cell.h"
#include "ordered_queue.h"
#include "task.h"
#include "thread_wake.h"

/* Some constants. */
#define queue_sizeinit 100          /* Initial ordered queue capacity */
#define queue_incoming_size 10240   /* Incoming task ring-buffer capacity per queue */
#define queue_struct_align 64       /* Queue structure alignment in bytes */

/* Counters. */
enum {
  queue_counter_swap = 0,
  queue_counter_count,
};
extern int queue_counter[queue_counter_count];

/** The queue struct.
 *  Grouped into cache-aligned (via _Alignas) groups based on usage patterns. */
struct queue {

  /* Computational queue lock and ordered queue state. */
  pthread_mutex_t lock;
  ordered_queue_t ordered_tasks;

  /* Computational backlog counters and incoming DEQ. */
  _Alignas(queue_struct_align) atomic_int count;
  atomic_uint count_incoming;
  _Atomic uint64_t work_backlog;
  struct task *tasks;
  int *tid_incoming;
  volatile unsigned int first_incoming, last_incoming;

  /* Worker synchronization state. */
  _Alignas(queue_struct_align) atomic_bool idle;
  const atomic_bool *shutdown;
  swift_thread_wake_type wake_event;

  /* Hot-task counter, isolated from frequently modified queue state. */
  _Alignas(queue_struct_align) atomic_uint hot_count;

} __attribute__((aligned(queue_struct_align)));

/* Function prototypes. */
struct task *queue_gettask(struct queue *q, bool blocking);
void queue_init(struct queue *q, struct task *tasks, const atomic_bool *shutdown);
void queue_shutdown(struct queue *q);
void queue_insert(struct queue *q, struct task *t);
void queue_clean(struct queue *q);
bool queue_is_idle(const struct queue *q);
void queue_wake(struct queue *q);
void queue_dump(int nodeID, int index, FILE *file, struct queue *q);

/* Number of tasks waiting to be processed by the queue. */
static inline int queue_task_backlog(const struct queue *q) {
  /* count_incoming is read BEFORE count. Tasks move from the incoming buffer
  * to the ordered list by incrementing count and then decrementing
  * count_incoming (with release), so reading in this order may briefly count
  * a task twice but never reports a queue holding a task as empty.
  * Keep the reads as separate statements: the order in which the operands
  * of + are read is unspecified.
  */
  const unsigned int incoming = atomic_load(&q->count_incoming);
  const int listed = atomic_load(&q->count);
  return (int)incoming + listed;
}

/* Total estimated computational workload in the queue backlog. */
static inline uint64_t queue_work_backlog(const struct queue *q) {
  return atomic_load_explicit(&q->work_backlog, memory_order_relaxed);
}

#endif /* SWIFT_QUEUE_H */
