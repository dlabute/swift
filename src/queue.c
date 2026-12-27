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

/* Config parameters. */
#include <config.h>

/* Some standard headers. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <float.h>

/* This object's header. */
#include "queue.h"

/* Local headers. */
#include "atomic.h"
#include "error.h"

#define queue_hot_weight FLT_MAX

/**
 * @brief Enqueue all tasks in the incoming DEQ.
 *
 * @param q The #queue, assumed to be locked.
 */
void queue_get_incoming(struct queue *q) {

  /* Loop over the incoming DEQ. */
  while (1) {

    /* Is there a next element? */
    const int ind = q->first_incoming % queue_incoming_size;
    if (q->tid_incoming[ind] < 0) break;

    /* Get the next offset off the DEQ. */
    const int offset = atomic_swap(&q->tid_incoming[ind], -1);
    atomic_inc(&q->first_incoming);

    /* Insert the task behind those of equal or greater weight.
     * Use a special high wait for hot tasks to force them to the top. */
    struct task *t = &q->tasks[offset];
    ordered_queue_insert(&q->ordered_tasks, t,
                         t->hot ? queue_hot_weight : t->weight);
    atomic_fetch_add_explicit(&q->count, 1, memory_order_relaxed);
    atomic_fetch_sub_explicit(&q->count_incoming, 1, memory_order_release);
  }
}

/**
 * @brief Insert a used tasks into the given queue.
 *
 * @param q The #queue.
 * @param t The #task.
 */
void queue_insert(struct queue *q, struct task *t) {

  /* Acquire the queue lock. */
  pthread_mutex_lock(&q->lock);

  /* Drain the incoming DEQ if it is full. */
  if (q->count_incoming == queue_incoming_size) queue_get_incoming(q);

  /* Insert the task into the incoming DEQ. */
  const int ind = q->last_incoming++ % queue_incoming_size;
  q->tid_incoming[ind] = t - q->tasks;
  atomic_fetch_add_explicit(&q->count_incoming, 1, memory_order_seq_cst);
  atomic_fetch_add_explicit(&q->work_backlog, t->cost, memory_order_relaxed);
  if (t->hot) atomic_fetch_add_explicit(&q->hot_count, 1, memory_order_relaxed);

  /* Release the queue lock. */
  pthread_mutex_unlock(&q->lock);

  /* Wake the runner assigned to this queue. */
  if (atomic_load(&q->idle)) queue_wake(q);
}

/**
 * @brief Initialize the given queue.
 *
 * @param q The #queue.
 * @param tasks List of tasks to which the queue indices refer to.
 */
void queue_init(struct queue *q, struct task *tasks,
                const atomic_bool *shutdown) {

  /* Set up the ordered queue. */
  ordered_queue_init(&q->ordered_tasks, queue_sizeinit);

  /* Set the tasks pointer. */
  q->tasks = tasks;

  /* Init counters. */
  atomic_init(&q->count, 0);
  atomic_init(&q->work_backlog, 0);
  atomic_init(&q->hot_count, 0);
  
  /* Init the queue lock and wake event. */
  if (pthread_mutex_init(&q->lock, NULL) != 0) error("Failed to init queue lock.");
  if (thread_wake_init(&q->wake_event) != 0) error("Failed to init queue wake event.");
  atomic_init(&q->idle, false);
  q->shutdown = shutdown;

    /* Init the incoming DEQ. */
  if ((q->tid_incoming = (int *)malloc(sizeof(int) * queue_incoming_size)) ==
      NULL)
    error("Failed to allocate queue incoming buffer.");
  for (int k = 0; k < queue_incoming_size; k++) {
    q->tid_incoming[k] = -1;
  }
  q->first_incoming = 0;
  q->last_incoming = 0;
  atomic_init(&q->count_incoming, 0);
}

bool queue_is_idle(const struct queue *q) {
  return atomic_load_explicit(&q->idle, memory_order_relaxed) &&
         q->count == 0 && q->count_incoming == 0;
}

/* Find, lock and extract the highest-priority actionable task.
 * Return NULL if none is actionable.
 * The queue mutex must already be held. */
static struct task *queue_extract_actionable_task(struct queue *q) {

  ordered_queue_t *ordered_tasks = &q->ordered_tasks;

  for (ordered_queue_node_t *node = ordered_queue_first(ordered_tasks);
       node != NULL; node = ordered_queue_next(ordered_tasks, node)) {
    struct task *t = (struct task *)node->item;

    if (task_lock(t)) {
      ordered_queue_remove(ordered_tasks, node);
      atomic_fetch_sub_explicit(&q->count, 1, memory_order_relaxed);
      atomic_fetch_sub_explicit(&q->work_backlog, t->cost, memory_order_relaxed);
      if (t->hot) atomic_fetch_sub_explicit(&q->hot_count, 1, memory_order_relaxed);

      return t;
    }
  }

  return NULL;
}

void queue_wake(struct queue *q) {
  if (thread_wake_signal(&q->wake_event) != 0) error("Failed to signal queue wake event.");
}

struct task *queue_gettask(struct queue *q, bool blocking) {

  /* Block until work or a wake-up notification. */
  if (blocking) {
    /* Announce idleness before the final check, so an insert either sees
     * idle and wakes us, or we see its task. */
    atomic_store(&q->idle, true);
    if (queue_task_backlog(q) == 0 && !*q->shutdown)
      if (thread_wake_wait(&q->wake_event) != 0) error("Failed to wait on queue wake event.");
    atomic_store(&q->idle, false);
  }

  /* Return immediately if shutting down. */
  if (*q->shutdown) { return NULL; }

  /* Lock the queue. */
  pthread_mutex_lock(&q->lock);

  /* Fill any tasks from the incoming DEQ. */
  queue_get_incoming(q);

  /* Extract the highest-priority actionable task. */
  struct task *res = queue_extract_actionable_task(q);

#ifdef SWIFT_DEBUG_CHECKS
  int count = 0;
  for (ordered_queue_node_t *node = ordered_queue_first(&q->ordered_tasks);
       node != NULL; node = ordered_queue_next(&q->ordered_tasks, node)) {
    const ordered_queue_node_t *next =
        ordered_queue_next(&q->ordered_tasks, node);
    if (next != NULL && node->weight < next->weight)
      error("Queue is disordered.");
    if (++count > q->count) error("Queue list is cyclic.");
  }
  if (count != q->count) error("Queue count is incorrect.");
#endif

  /* Release the queue lock. */
  pthread_mutex_unlock(&q->lock);
  return res;
}

void queue_shutdown(struct queue *q) {

  queue_wake(q);
}

void queue_clean(struct queue *q) {

  if (thread_wake_destroy(&q->wake_event) != 0) error("Failed to destroy queue wake event.");
  if (pthread_mutex_destroy(&q->lock) != 0) error("Failed to destroy queue lock.");
  ordered_queue_clean(&q->ordered_tasks);
  free(q->tid_incoming);
}
/**
 * @brief Dump a formatted list of tasks in the queue to the given file stream.
 *
 * @param nodeID the node id of this rank.
 * @param index a number for this queue, added to the output.
 * @param file the FILE stream, should opened for write.
 * @param q The task #queue.
 */
void queue_dump(int nodeID, int index, FILE *file, struct queue *q) {

  pthread_mutex_t *qlock = &q->lock;

  /* Grab the queue lock. */
  if (pthread_mutex_lock(qlock) != 0) error("Locking the qlock failed.\n");

  /* Fill any tasks from the incoming DEQ. */
  queue_get_incoming(q);

  /* Loop over the queue entries. */
  int k = 0;
  for (ordered_queue_node_t *node = ordered_queue_first(&q->ordered_tasks);
       node != NULL;
       node = ordered_queue_next(&q->ordered_tasks, node), k++) {
    struct task *t = (struct task *)node->item;

    fprintf(file, "%d %d %d %s %s %.2f\n", nodeID, index, k,
            taskID_names[t->type], subtaskID_names[t->subtype], t->weight);
  }

  /* Release the task lock. */
  if (pthread_mutex_unlock(qlock) != 0) error("Unlocking the qlock failed.\n");
}
