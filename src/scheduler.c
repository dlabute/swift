/*******************************************************************************
 * This file is part of SWIFT.
 * Copyright (c) 2012 Pedro Gonnet (pedro.gonnet@durham.ac.uk)
 *                    Matthieu Schaller (schaller@strw.leidenuniv.nl)
 *               2016 Peter W. Draper (p.w.draper@durham.ac.uk)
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
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

/* MPI headers. */
#ifdef WITH_MPI
#include "smpi.h"
#endif

/* This object's header. */
#include "scheduler.h"

/* Local headers. */
#include "atomic.h"
#include "cycle.h"
#include "engine.h"
#include "error.h"
#include "kernel_hydro.h"
#include "memuse.h"
#include "mpiuse.h"
#include "queue.h"
#include "sort_part.h"
#include "space.h"
#include "space_getsid.h"
#include "swift_intrinsics.h"
#include "task.h"
#include "threadpool.h"
#include "timers.h"
#include "version.h"

/**
 * @brief Re-set the list of active tasks.
 *
 * @param s The #scheduler.
 */
void scheduler_clear_active(struct scheduler *s) { s->active_count = 0; }

/**
 * @brief Add an unlock_task to the given task.
 *
 * @param s The #scheduler.
 * @param ta The unlocking #task.
 * @param tb The #task that will be unlocked.

 */
void scheduler_addunlock(struct scheduler *s, struct task *ta,
                         struct task *tb) {
#ifdef SWIFT_DEBUG_CHECKS
  if (ta == NULL) error("Unlocking task is NULL.");
  if (tb == NULL) error("Unlocked task is NULL.");
#endif

  /* Get the calling thread's dependency buffer. */
  int tid = threadpool_gettid();
  struct scheduler_unlock_buffer *buffer = &s->unlock_buffers[tid];

  /* Append the dependency to the thread-local buffer. */
  task_ptr_array_append(&buffer->unlocks, tb);
  swift_int_array_append(&buffer->unlock_ind, ta - s->tasks);
}

/**
 * @brief Describe the level at which the task are done.
 * WARNING: the order is supposed to be sorted from the root
 * to the leaf.
 */
enum task_dependency_level {
  task_dependency_level_top = 0,
  task_dependency_level_super,
  task_dependency_level_super_hydro,
  task_dependency_level_super_grav,
  task_dependency_level_none,
};

/**
 * @brief Add a #task to the #scheduler.
 *
 * @param s The #scheduler we are working in.
 * @param type The type of the task.
 * @param subtype The sub-type of the task.
 * @param flags The flags of the task.
 * @param implicit If true, only use this task to unlock dependencies, i.e.
 *        this task is never enqueued.
 * @param ci The first cell to interact.
 * @param cj The second cell to interact.
 */
struct task *scheduler_addtask(struct scheduler *s, enum task_types type,
                               enum task_subtypes subtype, long long flags,
                               int implicit, struct cell *ci, struct cell *cj) {
  /* Get the next free task. */
  const int ind = atomic_inc_relaxed(&s->nr_tasks);

  /* Overflow? */
  if (ind >= s->size)
    error(
        "Task list overflow (%d). Need to increase "
        "Scheduler:tasks_per_cell.",
        ind);

  /* Get a pointer to the new task. */
  struct task *t = &s->tasks[ind];

  /* Copy the data. */
  t->type = type;
  t->subtype = subtype;
  t->flags = flags;
  t->wait = 0;
  t->ci = ci;
  t->cj = cj;
  t->skip = 1; /* Mark tasks as skip by default. */
  t->implicit = implicit;
  t->hot = 0;
  t->weight = 0;
  t->cost = 0;
  t->rank = 0;
  t->nr_unlock_tasks = 0;
#ifdef SWIFT_DEBUG_TASKS
  t->rid = -1;
#endif
  t->tic = 0;
  t->toc = 0;
  t->total_ticks = 0;

  if (ci != NULL) cell_set_flag(ci, cell_flag_has_tasks);
  if (cj != NULL) cell_set_flag(cj, cell_flag_has_tasks);

  s->tasks_ind[ind] = ind;

  /* Return a pointer to the new task. */
  return t;
}

struct unlock_extra_data {
  struct scheduler *s;
  int *counts;
  int *offsets;
};

/* A slice references part of a thread-local buffer without copying its data. */
struct scheduler_unlock_slice {
  const int *unlock_ind;
  struct task *const *unlocks;
  size_t count;
};

/* Count outgoing and incoming dependencies directly from the per-thread buffers. */
static void scheduler_set_unlock_counts_cb(void *map_data, int num_elements,
                                            void *extra_data) {
  struct unlock_extra_data *data = extra_data;
  struct scheduler *s = data->s;
  int *counts = data->counts;
  const struct scheduler_unlock_slice *slices = map_data;

  for (int i = 0; i < num_elements; i++) {
    const int *unlock_ind = slices[i].unlock_ind;
    struct task *const *unlocks = slices[i].unlocks;
    const size_t count = slices[i].count;

    for (size_t k = 0; k < count; k++) {
      const int ind = unlock_ind[k];

      /* Count outgoing dependencies for the sorted dependency array. */
      if (atomic_inc(&counts[ind]) == INT_MAX)
        error(
            "Task (type=%s/%s) unlocking more than %lld other tasks!\n"
            "This likely a result of having tasks at vastly different levels"
            "in the tree.\nYou may want to play with the 'Scheduler' "
            "parameters to modify the task splitting strategy and reduce"
            "the difference in task depths.",
            taskID_names[s->tasks[ind].type],
            subtaskID_names[s->tasks[ind].subtype],
            (1LL << (8 * sizeof(int) - 1)) - 1);

      /* Count incoming dependencies for ranking in the same pass.
       * The wait counters were initialized to zero by scheduler_addtask(). */
      atomic_inc(&unlocks[k]->wait);
    }
  }
}

/* Sort dependencies directly from the per-thread buffers. */
static void scheduler_set_unlock_sorts_cb(void *map_data, int num_elements,
                                           void *extra_data) {
  struct unlock_extra_data *data = extra_data;
  struct task **unlocks = data->s->unlocks;
  int *offsets = data->offsets;
  const struct scheduler_unlock_slice *slices = map_data;

  for (int i = 0; i < num_elements; i++) {
    const int *unlock_ind = slices[i].unlock_ind;
    struct task *const *buffer_unlocks = slices[i].unlocks;
    const size_t count = slices[i].count;

    /* Reserve a unique destination slot within each source task's
     * dependency range. Several buffers may contain the same source task. */
    for (size_t k = 0; k < count; k++)
      unlocks[atomic_inc(&offsets[unlock_ind[k]])] = buffer_unlocks[k];
  }
}

/* Assign each task its dependency count and pointer into the sorted array. */
static void scheduler_set_unlock_pointers_cb(void *map_data, int num_elements,
                                              void *extra_data) {
  struct unlock_extra_data *data = extra_data;
  struct scheduler *s = data->s;
  struct task *tasks = map_data;

  /* Locate the dependency counts and offsets belonging to this chunk. */
  const size_t first = tasks - s->tasks;
  const int *counts = &data->counts[first];
  const int *offsets = &data->offsets[first];
  struct task **unlocks = s->unlocks;

  /* Each thread updates a distinct range of tasks. */
  for (int k = 0; k < num_elements; k++) {
    tasks[k].nr_unlock_tasks = counts[k];
    tasks[k].unlock_tasks = &unlocks[offsets[k]];
  }
}

/**
 * @brief Set the unlock pointers in each task.
 *
 * @param s The #scheduler.
 * @param tp the #threadpool.
 */
void scheduler_set_unlocks(struct scheduler *s, struct threadpool *tp) {

  /* Count the accumulated dependencies across all threads. */
  s->nr_unlocks = 0;
  for (int k = 0; k < tp->num_threads; k++)
    s->nr_unlocks += s->unlock_buffers[k].unlocks.count;

  /* Expand the final dependency array only when more capacity is required. */
  if (s->nr_unlocks > s->size_unlocks) {
    int new_size = s->nr_unlocks;
    if (s->size_unlocks <= INT_MAX / 2 && new_size < 2 * s->size_unlocks)
      new_size = 2 * s->size_unlocks;

    swift_free("unlocks", s->unlocks);
    s->unlocks = swift_malloc("unlocks", sizeof(struct task *) * new_size);
    if (s->unlocks == NULL) error("Failed to allocate unlocks.");

    s->size_unlocks = new_size;
  }

  /* Use the threadpool's usual chunk-sizing policy to balance work across
   * threads even when some dependency buffers are much larger than others. */
  size_t slice_size = s->nr_unlocks /
                      ((size_t)tp->num_threads * threadpool_default_chunk_ratio);
  if (slice_size == 0) slice_size = 1;

  /* Count the slices required to cover all thread-local buffers. */
  size_t nr_slices = 0;
  for (int k = 0; k < tp->num_threads; k++) {
    const size_t count = s->unlock_buffers[k].unlocks.count;
    nr_slices += count / slice_size + (count % slice_size != 0);
  }

  /* Build a list of slices shared by the counting and sorting passes.
   * Each slice references the original arrays; no dependencies are copied. */
  struct scheduler_unlock_slice *slices = NULL;
  if (nr_slices > 0) {
    slices = swift_malloc("unlock_slices",
                          sizeof(struct scheduler_unlock_slice) * nr_slices);
    if (slices == NULL) error("Failed to allocate unlock slices.");

    size_t ind = 0;
    for (int k = 0; k < tp->num_threads; k++) {
      const struct scheduler_unlock_buffer *buffer = &s->unlock_buffers[k];
      const size_t count = buffer->unlocks.count;

      for (size_t first = 0; first < count; first += slice_size) {
        const size_t remaining = count - first;
        slices[ind].unlock_ind = &buffer->unlock_ind.data[first];
        slices[ind].unlocks = &buffer->unlocks.data[first];
        slices[ind].count = remaining < slice_size ? remaining : slice_size;
        ind++;
      }
    }
  }

  /* Temporary extra data for the threadpool */
  struct unlock_extra_data extra_data;

  /* Store the counts for each task. */
  int *counts;
  if ((counts = (int *)swift_malloc("counts", sizeof(int) * s->nr_tasks)) ==
      NULL)
    error("Failed to allocate temporary counts array.");
  bzero(counts, sizeof(int) * s->nr_tasks);

  extra_data.s = s;
  extra_data.counts = counts;
  /* Count outgoing and incoming dependencies in one pass over the slices. */
  threadpool_map(tp, scheduler_set_unlock_counts_cb, slices, nr_slices,
                 sizeof(struct scheduler_unlock_slice), 1, &extra_data);

  /* Compute the offset for each unlock block. */
  int *offsets;
  if ((offsets = (int *)swift_malloc("offsets",
                                     sizeof(int) * (s->nr_tasks + 1))) == NULL)
    error("Failed to allocate temporary offsets array.");
  offsets[0] = 0;
  for (int k = 0; k < s->nr_tasks; k++) {
    offsets[k + 1] = offsets[k] + counts[k];

#ifdef SWIFT_DEBUG_CHECKS
    /* Check that we are not overflowing */
    if (offsets[k + 1] < 0) error("Task unlock offset array overflowing");
#endif
  }

  /* Fill the final dependency array directly from the thread-local slices. */
  extra_data.offsets = offsets;
  threadpool_map(tp, scheduler_set_unlock_sorts_cb, slices, nr_slices,
                 sizeof(struct scheduler_unlock_slice), 1, &extra_data);

  /* Re-set the offsets. */
  offsets[0] = 0;
  for (int k = 1; k < s->nr_tasks; k++)
    offsets[k] = offsets[k - 1] + counts[k - 1];

  /* Set the unlocks in the tasks in parallel. */
  threadpool_map(tp, scheduler_set_unlock_pointers_cb, s->tasks,
                 s->nr_tasks, sizeof(struct task),
                 threadpool_auto_chunk_size, &extra_data);

#ifdef SWIFT_DEBUG_CHECKS
  /* Verify that there are no duplicate unlocks. */
  for (int k = 0; k < s->nr_tasks; k++) {
    struct task *t = &s->tasks[k];
    for (int i = 0; i < t->nr_unlock_tasks; i++) {
      for (int j = i + 1; j < t->nr_unlock_tasks; j++) {
        if (t->unlock_tasks[i] == t->unlock_tasks[j])
          error("duplicate unlock! t->type=%s/%s unlocking type=%s/%s",
                taskID_names[t->type], subtaskID_names[t->subtype],
                taskID_names[t->unlock_tasks[i]->type],
                subtaskID_names[t->unlock_tasks[i]->subtype]);
      }
    }
  }
#endif

  /* Clean up. */
  if (slices != NULL) swift_free("unlock_slices", slices);
  swift_free("counts", counts);
  swift_free("offsets", offsets);
}

struct scheduler_rank_data {
  struct scheduler *s;
  int left;
  int rank;
};

/* Batch task-index reservations to reduce contention on the shared counter. */
#define scheduler_rank_batch_size 256

/* Reserve a contiguous range of task indices and populate it. */
static inline void scheduler_rank_flush(struct scheduler_rank_data *data,
                                        int *tid, const int *ready,
                                        const int count) {
  if (count == 0) return;

  /* Atomically reserve count slots so that concurrent threads write
   * to distinct, non-overlapping regions of the task-index array. */
  const int offset = atomic_add(&data->left, count);

  /* The reserved slots are private to this thread. All writes will
   * complete before the threadpool advances to the next dependency rank. */
  memcpy(&tid[offset], ready, sizeof(int) * count);
}

/* Identify the initial tasks that have no incoming dependencies. */
static void scheduler_rank_ready_cb(void *map_data, int num_elements,
                                    void *extra_data) {
  struct scheduler_rank_data *data = extra_data;
  struct scheduler *s = data->s;
  struct task *tasks = map_data;
  int *tid = s->tasks_ind;

  /* Accumulate ready task indices locally to avoid an atomic
   * reservation for every individual task. */
  int ready[scheduler_rank_batch_size];
  int count = 0;

  for (int k = 0; k < num_elements; k++) {
    if (tasks[k].wait == 0) {
      ready[count++] = &tasks[k] - s->tasks;

      /* Reserve and populate a batch when the local buffer is full. */
      if (count == scheduler_rank_batch_size) {
        scheduler_rank_flush(data, tid, ready, count);
        count = 0;
      }
    }
  }

  /* Publish any remaining task indices before returning. */
  scheduler_rank_flush(data, tid, ready, count);
}

/* Assign ranks to the current dependency level and discover the next level. */
static void scheduler_rank_level_cb(void *map_data, int num_elements,
                                    void *extra_data) {
  struct scheduler_rank_data *data = extra_data;

  /* Cache the invariant scheduler pointer and rank locally, avoiding
   * repeated reads from the cache line containing the shared counter. */
  struct scheduler *s = data->s;
  const int rank = data->rank;

  /* Read the current dependency level and append newly eligible tasks
   * beyond the end of that level in the scheduler's task-index array. */
  const int *tid = map_data;
  int *task_indices = s->tasks_ind;

  /* Accumulate the next dependency level in batches. */
  int ready[scheduler_rank_batch_size];
  int count = 0;

  for (int j = 0; j < num_elements; j++) {
    struct task *t = &s->tasks[tid[j]];
    t->rank = rank;

    /* Satisfy the dependencies associated with this task. */
    for (int k = 0; k < t->nr_unlock_tasks; k++) {
      struct task *u = t->unlock_tasks[k];

      /* Multiple threads may satisfy prerequisites of the same task.
       * Only the thread that removes the final prerequisite may add
       * that task to the next dependency level. */
      if (atomic_dec(&u->wait) == 1) {
        ready[count++] = u - s->tasks;

        /* Reserve and populate a batch when the local buffer is full. */
        if (count == scheduler_rank_batch_size) {
          scheduler_rank_flush(data, task_indices, ready, count);
          count = 0;
        }
      }
    }
  }

  /* Publish remaining tasks before the threadpool completes this level. */
  scheduler_rank_flush(data, task_indices, ready, count);
}

/**
 * @brief Sort the tasks in topological order over all queues.
 *
 * @param s The #scheduler.
 */
void scheduler_ranktasks(struct scheduler *s) {
  struct task *tasks = s->tasks;
  int *tid = s->tasks_ind;
  const int nr_tasks = s->nr_tasks;

  struct scheduler_rank_data data = {
      .s = s,
      .left = 0,
      .rank = 0
  };

  /* Incoming dependencies were counted by scheduler_set_unlocks().
   * Identify tasks with no incoming dependencies. */
  threadpool_map(s->threadpool, scheduler_rank_ready_cb,
                 tasks, nr_tasks, sizeof(struct task),
                 threadpool_auto_chunk_size, &data);

  /* Process successive dependency levels in parallel. */
  for (int j = 0; j < nr_tasks; data.rank++) {
    /* All tasks in the current rank must already have been discovered. */
    if (j == data.left)
      error("Unsatisfiable task dependencies detected.");

    /* Save the end of this rank before threads append the next rank. */
    const int left_old = data.left;

    /* The threadpool waits for every callback to complete before returning,
     * ensuring all task indices for the next rank have been published. */
    threadpool_map(s->threadpool, scheduler_rank_level_cb,
                   &tid[j], left_old - j, sizeof(int),
                   threadpool_auto_chunk_size, &data);

    j = left_old;
  }

#ifdef SWIFT_DEBUG_CHECKS
  /* Verify that the tasks were ranked correctly. */
  for (int k = 1; k < s->nr_tasks; k++)
    if (tasks[tid[k - 1]].rank > tasks[tid[k]].rank)
      error("Task ranking failed.");
#endif
}

/**
 * @brief (Re)allocate the task arrays.
 *
 * @param s The #scheduler.
 * @param size The maximum number of tasks in the #scheduler.
 */
void scheduler_reset(struct scheduler *s, int size) {

  /* Do we need to re-allocate? */
  if (size > s->size) {
    /* Free existing task lists if necessary. */
    scheduler_free_tasks(s);

    /* Allocate the new lists. */
    if (swift_memalign("tasks", (void **)&s->tasks, task_align,
                        size * sizeof(struct task)) != 0)
      error("Failed to allocate task array.");

    if ((s->tasks_ind = (int *)swift_malloc("tasks_ind", sizeof(int) * size)) ==  NULL)
      error("Failed to allocate task lists.");

    if ((s->tid_active =
             (int *)swift_malloc("tid_active", sizeof(int) * size)) == NULL)
      error("Failed to allocate active task lists.");
  }

  /* Reset the counters. */
  s->size = size;
  s->nr_tasks = 0;
  s->nr_unlocks = 0;

  /* Reset the per-thread dependency arrays. */
  for (int k = 0; k < s->threadpool->num_threads; k++) {
    task_ptr_array_clear(&s->unlock_buffers[k].unlocks);
    swift_int_array_clear(&s->unlock_buffers[k].unlock_ind);
  }

  s->active_count = 0;
  s->total_ticks = 0;

  /* Verify that the queues are empty and set their task pointers. */
  for (int k = 0; k < s->nr_queues; k++) {
    struct queue *q = &s->queues[k];
    pthread_mutex_lock(&q->lock);

    if (q->count != 0 || q->count_incoming != 0)
      error("Unexpected computational tasks remaining in queue.");
      
    q->tasks = s->tasks;
    pthread_mutex_unlock(&q->lock);
  }
}

void scheduler_wait_for_phase_completion(struct scheduler *s) {

  while (__atomic_load_n(&s->waiting, __ATOMIC_ACQUIRE) > 0)
    if (thread_wake_wait(&s->phase_completion_wake_event) != 0)
      error("Failed to wait for phase completion.");
}

static void scheduler_signal_phase_completion(struct scheduler *s) {

  if (thread_wake_signal(&s->phase_completion_wake_event) != 0)
    error("Failed to signal phase completion.");
}

/* Compute the weights of a range of tasks. */
static void scheduler_reweight_cb(void *map_data, int num_elements, void *data) {
  struct scheduler *s = data;
  int *tid = map_data;
  struct task *tasks = s->tasks;
  const int nodeID = s->nodeID;
  const float wscale = 0.001f;

  /* Run through the tasks backwards and set their weights. */
  for (int k = num_elements - 1; k >= 0; k--) {
    struct task *t = &tasks[tid[k]];
    float cost = 0.f;
    t->weight = 0.f;
    t->hot = 0;

    /* Use the longest downstream dependency path rather than summing all
     * branches, which can count shared downstream tasks multiple times. */
    for (int j = 0; j < t->nr_unlock_tasks; j++)
      t->weight = fmaxf(t->weight, t->unlock_tasks[j]->weight);

    const float count_i = (t->ci != NULL) ? t->ci->hydro.count : 0.f;
    const float count_j = (t->cj != NULL) ? t->cj->hydro.count : 0.f;
    const float gcount_i = (t->ci != NULL) ? t->ci->grav.count : 0.f;
    const float gcount_j = (t->cj != NULL) ? t->cj->grav.count : 0.f;
    const float scount_i = (t->ci != NULL) ? t->ci->stars.count : 0.f;
    const float scount_j = (t->cj != NULL) ? t->cj->stars.count : 0.f;
    const float sink_count_i = (t->ci != NULL) ? t->ci->sinks.count : 0.f;
    const float sink_count_j = (t->cj != NULL) ? t->cj->sinks.count : 0.f;
    const float bcount_i = (t->ci != NULL) ? t->ci->black_holes.count : 0.f;
    const float bcount_j = (t->cj != NULL) ? t->cj->black_holes.count : 0.f;

    switch (t->type) {
      case task_type_sort:
      case task_type_rt_sort:
        cost = wscale * intrinsics_popcount(t->flags) * count_i *
               (sizeof(int) * 8 - (count_i ? intrinsics_clz(count_i) : 0));
        break;

      case task_type_stars_sort:
        cost = wscale * intrinsics_popcount(t->flags) * scount_i *
               (sizeof(int) * 8 - (scount_i ? intrinsics_clz(scount_i) : 0));
        break;

      case task_type_stars_resort:
        cost = wscale * intrinsics_popcount(t->flags) * scount_i *
               (sizeof(int) * 8 - (scount_i ? intrinsics_clz(scount_i) : 0));
        break;

      case task_type_self:
        if (t->subtype == task_subtype_grav) {
          cost = 1.f * (wscale * gcount_i) * gcount_i;
        } else if (t->subtype == task_subtype_external_grav) {
          cost = 1.f * wscale * gcount_i;
        } else if (t->subtype == task_subtype_stars_density ||
                   t->subtype == task_subtype_stars_prep1 ||
                   t->subtype == task_subtype_stars_prep2 ||
                   t->subtype == task_subtype_stars_feedback) {
          cost = 1.f * (wscale * scount_i) * count_i;
        } else if (t->subtype == task_subtype_sink_density ||
                   t->subtype == task_subtype_sink_swallow ||
                   t->subtype == task_subtype_sink_do_gas_swallow) {
          cost = 1.f * (wscale * sink_count_i) * count_i;
        } else if (t->subtype == task_subtype_sink_do_sink_swallow) {
          cost = 1.f * (wscale * sink_count_i) * sink_count_i;
        } else if (t->subtype == task_subtype_bh_density ||
                   t->subtype == task_subtype_bh_swallow ||
                   t->subtype == task_subtype_bh_feedback) {
          cost = 1.f * (wscale * bcount_i) * count_i;
        } else if (t->subtype == task_subtype_do_gas_swallow) {
          cost = 1.f * wscale * count_i;
        } else if (t->subtype == task_subtype_do_bh_swallow) {
          cost = 1.f * wscale * bcount_i;
        } else if (t->subtype == task_subtype_density ||
                   t->subtype == task_subtype_gradient ||
                   t->subtype == task_subtype_force ||
                   t->subtype == task_subtype_limiter) {
          cost = 1.f * (wscale * count_i) * count_i;
        } else if (t->subtype == task_subtype_rt_gradient) {
          cost = 1.f * wscale * scount_i * count_i;
        } else if (t->subtype == task_subtype_rt_transport) {
          cost = 1.f * wscale * scount_i * count_i;
        } else {
          error("Untreated sub-type for selfs: %s",
                subtaskID_names[t->subtype]);
        }
        break;

      case task_type_pair:
#ifdef SWIFT_DEBUG_CHECKS
        if (t->flags < 0) error("Negative flag value!");
#endif
        if (t->subtype == task_subtype_grav) {
          if (t->ci->nodeID != nodeID || t->cj->nodeID != nodeID)
            cost = 3.f * (wscale * gcount_i) * gcount_j;
          else
            cost = 2.f * (wscale * gcount_i) * gcount_j;
        } else if (t->subtype == task_subtype_stars_density ||
                   t->subtype == task_subtype_stars_prep1 ||
                   t->subtype == task_subtype_stars_prep2 ||
                   t->subtype == task_subtype_stars_feedback) {
          if (t->ci->nodeID != nodeID) {
            cost = 3.f * (wscale * count_i) * scount_j * sid_scale[t->flags];
          } else if (t->cj->nodeID != nodeID) {
            cost = 3.f * (wscale * scount_i) * count_j * sid_scale[t->flags];
          } else {
            cost = 2.f * wscale * (scount_i * count_j + scount_j * count_i) *
                   sid_scale[t->flags];
          }

        } else if (t->subtype == task_subtype_sink_density ||
                   t->subtype == task_subtype_sink_swallow ||
                   t->subtype == task_subtype_sink_do_gas_swallow) {
          if (t->ci->nodeID != nodeID) {
            cost =
                3.f * (wscale * count_i) * sink_count_j * sid_scale[t->flags];
          } else if (t->cj->nodeID != nodeID) {
            cost =
                3.f * (wscale * sink_count_i) * count_j * sid_scale[t->flags];
          } else {
            cost = 2.f * wscale *
                   (sink_count_i * count_j + sink_count_j * count_i) *
                   sid_scale[t->flags];
          }

        } else if (t->subtype == task_subtype_sink_do_sink_swallow) {
          if (t->ci->nodeID != nodeID) {
            cost = 3.f * (wscale * sink_count_i) * sink_count_j *
                   sid_scale[t->flags];
          } else if (t->cj->nodeID != nodeID) {
            cost = 3.f * (wscale * sink_count_i) * sink_count_j *
                   sid_scale[t->flags];
          } else {
            cost = 2.f * wscale *
                   (sink_count_i * sink_count_j + sink_count_j * sink_count_i) *
                   sid_scale[t->flags];
          }
        } else if (t->subtype == task_subtype_bh_density ||
                   t->subtype == task_subtype_bh_swallow ||
                   t->subtype == task_subtype_bh_feedback) {
          if (t->ci->nodeID != nodeID) {
            cost = 3.f * (wscale * count_i) * bcount_j * sid_scale[t->flags];
          } else if (t->cj->nodeID != nodeID) {
            cost = 3.f * (wscale * bcount_i) * count_j * sid_scale[t->flags];
          } else {
            cost = 2.f * wscale * (bcount_i * count_j + bcount_j * count_i) *
                   sid_scale[t->flags];
          }

        } else if (t->subtype == task_subtype_do_gas_swallow) {
          cost = 1.f * wscale * (count_i + count_j);

        } else if (t->subtype == task_subtype_do_bh_swallow) {
          cost = 1.f * wscale * (bcount_i + bcount_j);

        } else if (t->subtype == task_subtype_density ||
                   t->subtype == task_subtype_gradient ||
                   t->subtype == task_subtype_force ||
                   t->subtype == task_subtype_limiter) {
          if (t->ci->nodeID != nodeID || t->cj->nodeID != nodeID) {
            cost = 3.f * (wscale * count_i) * count_j * sid_scale[t->flags];
          } else {
            cost = 2.f * (wscale * count_i) * count_j * sid_scale[t->flags];
          }
        } else if (t->subtype == task_subtype_rt_gradient) {
          cost = 1.f * wscale * count_i * count_j;
        } else if (t->subtype == task_subtype_rt_transport) {
          cost = 1.f * wscale * count_i * count_j;
        } else {
          error("Untreated sub-type for pairs: %s",
                subtaskID_names[t->subtype]);
        }
        break;

      case task_type_ghost:
        /* Ghost tasks are hard to cost as they depend on how many smoothing
         * lengths have not converged, which is unknown until the task runs.
         * Set a cost for the worst-case scenario where every particle needs
         * another neighbour search over the hydro super-cell.
         * Like the pair and self costs, this assumes all particles are
         * active. Without this, a cost linear in count_i would be negligible
         * compared to those, making ghosts look free when balancing the queues. */
        cost = (wscale * count_i) * t->ci->hydro.super->hydro.count;
        t->hot = 1;
        break;
      case task_type_extra_ghost:
        cost = wscale * count_i;
        t->hot = 1;
        break;
      case task_type_stars_ghost:
        /* As with task_type_ghost: assume the worst case, where every star
         * needs another search for gas neighbours over the hydro super-cell. */
        cost = (wscale * scount_i) * t->ci->hydro.super->hydro.count;
        t->hot = 1;
        break;
      case task_type_bh_density_ghost:
        if (t->ci == t->ci->hydro.super) cost = wscale * bcount_i;
        break;
      case task_type_bh_swallow_ghost2:
        /* Ghost2 is an implicit dependency task, so zero cost. */
        break;
      case task_type_bh_swallow_ghost3:
        /* Ghost3 performs the actual black hole swallow ghost computation. */
        if (t->ci == t->ci->hydro.super) cost = wscale * bcount_i;
        break;
      case task_type_sink_density_ghost:
        if (t->ci == t->ci->hydro.super) cost = wscale * sink_count_i;
        break;
      case task_type_drift_part:
        cost = wscale * count_i;
        break;
      case task_type_drift_gpart:
        cost = wscale * gcount_i;
        break;
      case task_type_drift_spart:
        cost = wscale * scount_i;
        break;
      case task_type_drift_sink:
        cost = wscale * sink_count_i;
        break;
      case task_type_drift_bpart:
        cost = wscale * bcount_i;
        break;
      case task_type_init_grav:
        cost = wscale * gcount_i;
        break;
      case task_type_grav_down:
        cost = wscale * gcount_i;
        break;
      case task_type_grav_long_range:
        cost = wscale * gcount_i;
        break;
      case task_type_grav_mm:
        cost = wscale * (gcount_i + gcount_j);
        break;
      case task_type_end_hydro_force:
        cost = wscale * count_i;
        break;
      case task_type_end_grav_force:
        cost = wscale * gcount_i;
        break;
      case task_type_cooling:
        cost = wscale * count_i;
        break;
      case task_type_star_formation:
        cost = wscale * (count_i + scount_i);
        break;
      case task_type_star_formation_sink:
        cost = wscale * (sink_count_i + scount_i);
        break;
      case task_type_sink_formation:
        cost = wscale * (count_i + sink_count_i);
        break;
      case task_type_rt_ghost1:
        cost = wscale * count_i;
        break;
      case task_type_rt_ghost2:
        cost = wscale * count_i;
        break;
      case task_type_rt_tchem:
        cost = wscale * count_i;
        break;
      case task_type_rt_advance_cell_time:
      case task_type_rt_collect_times:
        cost = wscale;
        break;
      case task_type_csds:
        cost =
            wscale * (count_i + gcount_i + scount_i + sink_count_i + bcount_i);
        break;
      case task_type_kick1:
        cost =
            wscale * (count_i + gcount_i + scount_i + sink_count_i + bcount_i);
        break;
      case task_type_kick2:
        cost =
            wscale * (count_i + gcount_i + scount_i + sink_count_i + bcount_i);
        break;
      case task_type_timestep:
        cost =
            wscale * (count_i + gcount_i + scount_i + sink_count_i + bcount_i);
        break;
      case task_type_timestep_limiter:
        cost = wscale * count_i;
        break;
      case task_type_timestep_sync:
        cost = wscale * count_i;
        break;
      case task_type_pack:
      case task_type_unpack:
        if (t->subtype == task_subtype_limiter)
          cost = wscale * count_i;
        else if (t->subtype == task_subtype_gpart)
          cost = wscale * gcount_i;
        break;
      case task_type_send:
      case task_type_recv:
        t->hot = 1;
        cost = wscale * count_i;
        break;
      default:
        cost = 0;
        break;
    }
    t->cost = cost;
    t->weight += cost;
  }
}

/**
 * @brief Compute the task weights in reverse dependency rank order.
 *
 * @param s The #scheduler.
 * @param verbose Are we talkative?
 */
void scheduler_reweight(struct scheduler *s, int verbose) {
  const ticks tic = getticks();
  struct task *tasks = s->tasks;
  int *tid = s->tasks_ind;

  /* Process each dependency rank in reverse order. */
  for (int end = s->nr_tasks; end > 0;) {
    const int rank = tasks[tid[end - 1]].rank;

    /* Find the first task of this rank using binary search. */
    int first = 0, last = end - 1;
    while (first < last) {
      const int mid = first + (last - first) / 2;
      if (tasks[tid[mid]].rank < rank)
        first = mid + 1;
      else
        last = mid;
    }

    /* All tasks within this rank can be weighted independently. */
    threadpool_map(s->threadpool, scheduler_reweight_cb,
                   &tid[first], end - first, sizeof(int),
                   threadpool_auto_chunk_size, s);

    end = first;
  }

  if (verbose)
    message("took %.3f %s.", clocks_from_ticks(getticks() - tic),
            clocks_getunit());
}


/**
 * @brief #threadpool_map function which runs through the task
 *        graph and re-computes the task wait counters.
 *
 * @param map_data the index of tasks in this pool thread.
 * @param num_elements the number of indexes in this pool thread
 * @param extra_data The scheduler.
 */
void scheduler_rewait_mapper(void *map_data, int num_elements,
                             void *extra_data) {
  struct scheduler *s = (struct scheduler *)extra_data;
  const int *tid = (int *)map_data;

  for (int ind = 0; ind < num_elements; ind++) {
    struct task *t = &s->tasks[tid[ind]];

    /* Ignore skipped tasks. */
    if (t->skip) continue;

    /* Increment the task's own wait counter for the enqueueing. */
    atomic_inc(&t->wait);

#ifdef SWIFT_DEBUG_CHECKS
    /* Check that we don't have more waits that what can be stored. */
    if (t->wait < 0)
      error("Task (type=%s/%s) unlocked by more than %lld tasks!",
            taskID_names[t->type], subtaskID_names[t->subtype],
            (1LL << (8 * sizeof(t->wait) - 1)) - 1);
#endif

    /* Sets the waits of the dependencies */
    for (int k = 0; k < t->nr_unlock_tasks; k++) {
      struct task *u = t->unlock_tasks[k];
      atomic_inc(&u->wait);
    }
  }
}

/**
 * @brief #threadpool_map function which runs through the task graph and
 *        enqueues the ready tasks.
 *
 * @param map_data the index of tasks in this pool thread.
 * @param num_elements the number of indexes in this pool thread
 * @param extra_data The scheduler.
 */
void scheduler_enqueue_mapper(void *map_data, int num_elements, void *extra_data) {
  struct scheduler *s = (struct scheduler *)extra_data;
  const int *tid = (int *)map_data;
  struct task *tasks = s->tasks;
  for (int ind = 0; ind < num_elements; ind++) {
    struct task *t = &tasks[tid[ind]];
    if (atomic_dec(&t->wait) == 1 && !t->skip) {
      scheduler_enqueue(s, t);
    }
  }
}

/* Make an idle runner the watcher and wake it. If none is idle, there is no
 * watcher until a runner next runs out of work. */
static void scheduler_wake_idle_watcher(struct scheduler *s) {
  if (!(s->flags & scheduler_flag_steal)) return;

  /* Start at a random queue to spread stealing across workers. */
  unsigned int seed = (unsigned int)getticks();
  const int start = rand_r(&seed) % s->nr_queues;

  for (int i = 0; i < s->nr_queues; i++) {
    const int k = (start + i) % s->nr_queues;
    if (queue_is_idle(&s->queues[k])) {
      atomic_store(&s->watcher_qid, k);
      queue_wake(&s->queues[k]);
      return;
    }
  }

  /* No runner is idle. */
  atomic_store(&s->watcher_qid, -1);
}

/**
 * @brief Start the scheduler, i.e. fill the queues with ready tasks.
 *
 * @param s The #scheduler.
 */
void scheduler_start(struct scheduler *s) {

  /* Re-wait the tasks. */
  if (s->active_count > 1000) {
    threadpool_map(s->threadpool, scheduler_rewait_mapper, s->tid_active,
                   s->active_count, sizeof(int), threadpool_auto_chunk_size, s);
  } else {
    scheduler_rewait_mapper(s->tid_active, s->active_count, s);
  }

  /* Loop over the tasks and enqueue whoever is ready. */
  if (s->active_count > 1000) {
    threadpool_map(s->threadpool, scheduler_enqueue_mapper, s->tid_active,
                   s->active_count, sizeof(int), threadpool_auto_chunk_size, s);
  } else {
    scheduler_enqueue_mapper(s->tid_active, s->active_count, s);
  }

  /* Clear the list of active tasks. */
  s->active_count = 0;

  /* Start the phase with a watcher awake. */
  scheduler_wake_idle_watcher(s);
}

static int scheduler_get_least_occupied_queue(const struct scheduler *s,
                                              int excluded_qid) {

  int qid = -1;
  uint64_t min_depth = UINT64_MAX;

  /* Visit each queue at most once, starting at a random offset. */
  unsigned int seed = (unsigned int)getticks();
  const int start = rand_r(&seed) % s->nr_queues;
  for (int i = 0; i < s->nr_queues; i++) {
    const int k = (start + i) % s->nr_queues;
    if (k == excluded_qid) continue;   /* Skip the excluded queue. */

    struct queue *q = &s->queues[k];
    if (queue_is_idle(q)) return k;    /* Return the first idle queue */

    const uint64_t depth = queue_work_backlog(q);
    if (depth < min_depth) {  /* Store the least occupied queue. */
      qid = k;
      min_depth = depth;
    }
  }
  return qid;
}

#ifdef WITH_MPI
/* Select the least occupied queue whose runner is awake. Fall back to an
 * idle queue only if every runner is idle. */
static int scheduler_get_least_occupied_working_queue(const struct scheduler *s) {

  int qid = -1, idle_qid = -1;
  uint64_t min_q_depth = UINT64_MAX;

  /* Visit each queue at most once, starting at a random offset. */
  unsigned int seed = (unsigned int)getticks();
  const int start = rand_r(&seed) % s->nr_queues;
  for (int i = 0; i < s->nr_queues; i++) {
    const int k = (start + i) % s->nr_queues;
    const struct queue *q = &s->queues[k];

    /* Skip sleeping runners, but remember one as a fallback. */
    if (atomic_load_explicit(&q->idle, memory_order_relaxed)) {
      if (idle_qid < 0) idle_qid = k;
      continue;
    }

    /* Select the awake queue with the lowest computational backlog. */
    const uint64_t q_depth = queue_work_backlog(q);
    if (q_depth < min_q_depth) {
      qid = k;
      min_q_depth = q_depth;
      if (q_depth == 0) break;
    }
  }
  return (qid >= 0) ? qid : idle_qid;
}

/* The transfer is complete. Leave unpacking, cleanup and dependencies to
 * the runner, just as for other ready tasks. */
static void scheduler_communication_complete_cb(void *data, size_t length,
                                                void *cb_data) {
  (void)data;
  (void)length;
  struct task *t = cb_data;
  struct scheduler *s = t->scheduler;

  /* Default to the foreign cell's owner; otherwise pick a working runner. */
  int qid = (t->ci->super != NULL) ? t->ci->super->owner : -1;
  if (qid < 0) qid = scheduler_get_least_occupied_working_queue(s);
  mpiuse_log_allocation(t->type, t->subtype, t, 0, 0, 0, 0);

  /* Enqueue the completed communication as a task. */
  t->cost = 0;  /* The communication is done, so the cost to execute is low. */
  queue_insert(&s->queues[qid], t);
}

static void scheduler_submit_communication(struct scheduler *s, struct task *t,
                                           void *buff, size_t size) {
  const int sending = t->type == task_type_send;
  if (t->flags < 0 || t->flags > INT_MAX)
    error("Invalid communication task tag %lld.", t->flags);
  const SMPIEnvelope envelope = {
      .peer_rank = sending ? t->cj->nodeID : t->ci->nodeID,
      .message_tag = (int)t->flags,
      .message_context = subtask_message_contexts[t->subtype]};

  /* Count the transfer before submission, even if the callback runs
   * immediately. Only scheduler_done() removes it from the count. */
  t->scheduler = s;
  atomic_inc(&s->waiting);
  mpiuse_log_allocation(t->type, t->subtype, t, 1, size, envelope.peer_rank,
                        envelope.message_tag);

  if (sending)
    smpi_send(envelope, buff, size, scheduler_communication_complete_cb, t);
  else
    smpi_recv(envelope, buff, size, scheduler_communication_complete_cb, t);
}
#endif

/**
 * @brief Put a task on one of the queues.
 *
 * @param s The #scheduler.
 * @param t The #task.
 */
void scheduler_enqueue(struct scheduler *s, struct task *t) {

  /* Ignore skipped tasks */
  if (t->skip) return;

  /* If this is an implicit task, just pretend it's done. */
  if (t->implicit) {
#ifdef SWIFT_DEBUG_CHECKS
    t->ti_run = s->space->e->ti_current;

    /* Mark that we have run this task on these cells */
    if (t->ci != NULL) {
      t->ci->tasks_executed[t->type]++;
      t->ci->subtasks_executed[t->subtype]++;
    }
    if (t->cj != NULL) {
      t->cj->tasks_executed[t->type]++;
      t->cj->subtasks_executed[t->subtype]++;
    }
#endif
    t->skip = 1;
    for (int j = 0; j < t->nr_unlock_tasks; j++) {
      struct task *t2 = t->unlock_tasks[j];
      if (atomic_dec(&t2->wait) == 1) scheduler_enqueue(s, t2);
    }
  }

  /* Otherwise, look for a suitable queue. */
  else {
    /* Find the previous owner for each task type, and do
     * any pre-processing needed. */
    short int qid = -1;
    short int *owner = NULL;
    switch (t->type) {
      case task_type_self:
        if (t->subtype == task_subtype_grav ||
            t->subtype == task_subtype_external_grav) {
          qid = t->ci->grav.super->owner;
          owner = &t->ci->grav.super->owner;
        } else {
          qid = t->ci->hydro.super->owner;
          owner = &t->ci->hydro.super->owner;
        }
        break;
      case task_type_sort:
      case task_type_drift_part:
        qid = t->ci->hydro.super->owner;
        owner = &t->ci->hydro.super->owner;
        break;
      case task_type_ghost:
      case task_type_stars_ghost:
        /* Distribute ghost tasks across the least occupied queues
         * to hopefully unlock dependent tasks earlier. */
        break;
      case task_type_drift_gpart:
        qid = t->ci->grav.super->owner;
        owner = &t->ci->grav.super->owner;
        break;
      case task_type_kick1:
      case task_type_kick2:
      case task_type_csds:
      case task_type_stars_sort:
      case task_type_timestep:
        qid = t->ci->super->owner;
        owner = &t->ci->super->owner;
        break;
      case task_type_pair:   /* Decide which pair should own the task */
        qid = t->ci->super->owner;
        owner = &t->ci->super->owner;
        int cj_qid = t->cj->super->owner;

        if (qid < 0) {           /* No ci queue, so no decision. Use cj. */
          qid = cj_qid;
          owner = &t->cj->super->owner;
          break;
        }
        if (cj_qid < 0) break;   /* No cj. No decision to make. */

        /* Select ci or cj with the smallest computational backlog. */
        const uint64_t depth = queue_work_backlog(&s->queues[qid]);
        const uint64_t cj_depth = queue_work_backlog(&s->queues[cj_qid]);
        if( depth > cj_depth ) {
          qid = cj_qid;
          owner = &t->cj->super->owner;
        }
        break;

      case task_type_recv:
#ifdef WITH_MPI
      {
        size_t size = 0;
        void *buff = NULL;

        if (t->subtype == task_subtype_tend) {

          size = t->ci->mpi.pcell_size * sizeof(struct pcell_step);
          buff = t->buff = malloc(size);

        } else if (t->subtype == task_subtype_part_swallow) {

          size = t->ci->hydro.count * sizeof(struct black_holes_part_data);
          buff = t->buff = malloc(size);

        } else if (t->subtype == task_subtype_bpart_merger) {
          size =
              sizeof(struct black_holes_bpart_data) * t->ci->black_holes.count;
          buff = t->buff = malloc(size);

        } else if (t->subtype == task_subtype_xv ||
                   t->subtype == task_subtype_rt_gradient ||
                   t->subtype == task_subtype_rt_transport) {

          size = t->ci->hydro.count * sizeof(struct part);
          buff = t->ci->hydro.parts;

        } else if (t->subtype == task_subtype_rho ||
                   t->subtype == task_subtype_gradient ||
                   t->subtype == task_subtype_part_prep1) {

          /* Room for every particle; the sender usually sends far fewer. */
          count = size = cell_packed_parts_message_size(t->ci->hydro.count);
          buff = t->buff = malloc(size);
          if (buff == NULL)
            error("Failed to allocate a packed gas particle recv buffer.");

        } else if (t->subtype == task_subtype_limiter) {

          size = t->ci->hydro.count * sizeof(timebin_t);
          if (posix_memalign((void **)&buff, SWIFT_CACHE_ALIGNMENT, size) != 0)
            error("Error allocating timebin recv buffer");
          t->buff = buff;
          task_get_unique_dependent(t)->buff = buff;

        } else if (t->subtype == task_subtype_gpart) {

          size = t->ci->grav.count * sizeof(struct gpart_foreign);
          buff = t->ci->grav.parts_foreign;

        } else if (t->subtype == task_subtype_fof) {

          size = t->ci->grav.count * sizeof(struct gpart_fof_foreign);
          buff = t->ci->grav.parts_fof_foreign;

        } else if (t->subtype == task_subtype_spart_density ||
                   t->subtype == task_subtype_spart_prep2) {

          size = t->ci->stars.count * sizeof(struct spart);
          buff = t->ci->stars.parts;

        } else if (t->subtype == task_subtype_bpart_rho ||
                   t->subtype == task_subtype_bpart_feedback) {

          size = t->ci->black_holes.count * sizeof(struct bpart);
          buff = t->ci->black_holes.parts;

        } else if (t->subtype == task_subtype_sf_counts) {

          size = t->ci->mpi.pcell_size * sizeof(struct pcell_sf_stars);
          buff = t->buff = malloc(size);

        } else if (t->subtype == task_subtype_grav_counts) {

          size = t->ci->mpi.pcell_size * sizeof(struct pcell_sf_grav);
          buff = t->buff = malloc(size);

        } else {
          error("Unknown communication sub-type");
        }

        scheduler_submit_communication(s, t, buff, size);
      }
#else
        error("SWIFT was not compiled with MPI support.");
#endif
      return;
      case task_type_send:
#ifdef WITH_MPI
      {
        size_t size = 0;
        void *buff = NULL;

        if (t->subtype == task_subtype_tend) {

          size = t->ci->mpi.pcell_size * sizeof(struct pcell_step);
          buff = t->buff = malloc(size);
          cell_pack_end_step(t->ci, (struct pcell_step *)buff);

        } else if (t->subtype == task_subtype_part_swallow) {

          size = t->ci->hydro.count * sizeof(struct black_holes_part_data);
          buff = t->buff = malloc(size);
          cell_pack_part_swallow(t->ci, (struct black_holes_part_data *)buff);

        } else if (t->subtype == task_subtype_bpart_merger) {

          size =
              sizeof(struct black_holes_bpart_data) * t->ci->black_holes.count;
          buff = t->buff = malloc(size);
          cell_pack_bpart_swallow(t->ci,
                                  (struct black_holes_bpart_data *)t->buff);

        } else if (t->subtype == task_subtype_xv ||
                   t->subtype == task_subtype_rt_gradient ||
                   t->subtype == task_subtype_rt_transport) {

          size = t->ci->hydro.count * sizeof(struct part);
          buff = t->ci->hydro.parts;

        } else if (t->subtype == task_subtype_rho ||
                   t->subtype == task_subtype_gradient ||
                   t->subtype == task_subtype_part_prep1) {

          buff = t->buff =
              malloc(cell_packed_parts_message_size(t->ci->hydro.count));
          if (buff == NULL)
            error("Failed to allocate a packed gas particle send buffer.");
          count = size = cell_pack_changed_parts(t->ci, t->subtype,
                                                 s->space->e, (char *)buff);

        } else if (t->subtype == task_subtype_limiter) {

          size = t->ci->hydro.count * sizeof(timebin_t);
          buff = t->buff;

        } else if (t->subtype == task_subtype_gpart) {

          size = t->ci->grav.count * sizeof(struct gpart_foreign);
          buff = t->buff;

        } else if (t->subtype == task_subtype_fof) {

          size = t->ci->grav.count * sizeof(struct gpart_fof_foreign);
          buff = t->buff;

        } else if (t->subtype == task_subtype_spart_density ||
                   t->subtype == task_subtype_spart_prep2) {

          size = t->ci->stars.count * sizeof(struct spart);
          buff = t->ci->stars.parts;

        } else if (t->subtype == task_subtype_bpart_rho ||
                   t->subtype == task_subtype_bpart_feedback) {

          size = t->ci->black_holes.count * sizeof(struct bpart);
          buff = t->ci->black_holes.parts;

        } else if (t->subtype == task_subtype_sf_counts) {

          size = t->ci->mpi.pcell_size * sizeof(struct pcell_sf_stars);
          buff = t->buff = malloc(size);
          cell_pack_sf_counts(t->ci, (struct pcell_sf_stars *)t->buff);

        } else if (t->subtype == task_subtype_grav_counts) {

          size = t->ci->mpi.pcell_size * sizeof(struct pcell_sf_grav);
          buff = t->buff = malloc(size);
          cell_pack_grav_counts(t->ci, (struct pcell_sf_grav *)t->buff);

        } else {
          error("Unknown communication sub-type");
        }

        scheduler_submit_communication(s, t, buff, size);
      }
#else
        error("SWIFT was not compiled with MPI support.");
#endif
      return;
      default:
        qid = -1;
    }

    if (qid >= s->nr_queues) error("Bad computed qid.");

    /* If no qid, find the least occupied queue. */
    if (qid < 0) qid = scheduler_get_least_occupied_queue(s, -1);

    /* Save qid as owner for next time a task accesses this cell. */
    if (owner != NULL) *owner = qid;

    /* Increase the waiting counter. */
    atomic_inc(&s->waiting);

    /* Insert the task into that queue. */
    queue_insert(&s->queues[qid], t);
  }
}

void scheduler_shutdown(struct scheduler *s) {
  /* Prevent workers from returning to sleep. */
  s->shutdown = true;
  
  for (int k = 0; k < s->nr_queues; k++) {
    queue_shutdown(&s->queues[k]);
  }
}

/**
 * @brief Take care of a tasks dependencies.
 *
 * @param s The #scheduler.
 * @param t The finished #task.
 *
 * @return A pointer to the next task, if a suitable one has
 *         been identified.
 */
struct task *scheduler_done(struct scheduler *s, struct task *t) {
  /* Release whatever locks this task held. */
  if (!t->implicit) task_unlock(t);

  /* Loop through the dependencies and add them to a queue if
     they are ready. */
  for (int k = 0; k < t->nr_unlock_tasks; k++) {
    struct task *t2 = t->unlock_tasks[k];
    if (t2->skip) continue;

    const int res = atomic_dec(&t2->wait);
    if (res < 1) {
      error("Negative wait!");
    } else if (res == 1) {
      TIMER_TIC
      scheduler_enqueue(s, t2);
      TIMER_TOC(timer_scheduler_enqueue);
    }
  }

    /* Mark the task as skip. Must be done before decrementing s->waiting. */
  t->skip = 1;

  /* Task definitely done. */
  if (!t->implicit) {
    t->toc = getticks();
    t->total_ticks += t->toc - t->tic;
    
    /* Signal a shutdown when the last outstanding task completes. */
    if (atomic_dec(&s->waiting) == 1) scheduler_signal_phase_completion(s);    
  }

  /* Return the next best task. Note that we currently do not
     implement anything that does this, as getting it to respect
     priorities is too tricky and currently unnecessary. */
  return NULL;
}

/**
 * @brief Resolve a single dependency by hand.
 *
 * @param s The #scheduler.
 * @param t The dependent #task.
 *
 * @return A pointer to the next task, if a suitable one has
 *         been identified.
 */
struct task *scheduler_unlock(struct scheduler *s, struct task *t) {
  /* Loop through the dependencies and add them to a queue if
     they are ready. */
  for (int k = 0; k < t->nr_unlock_tasks; k++) {
    struct task *t2 = t->unlock_tasks[k];
    const int res = atomic_dec(&t2->wait);
    if (res < 1) {
      error("Negative wait!");
    } else if (res == 1) {
      TIMER_TIC
      scheduler_enqueue(s, t2);
      TIMER_TOC(timer_scheduler_enqueue);
    }
  }

  /* Task definitely done. */
  if (!t->implicit) {
    t->toc = getticks();
    t->total_ticks += t->toc - t->tic;

    /* Signal a shutdown when the last outstanding task completes. */
    if (atomic_dec(&s->waiting) == 1) scheduler_signal_phase_completion(s);    
  }

  /* Return the next best task. Note that we currently do not
     implement anything that does this, as getting it to respect
     priorities is too tricky and currently unnecessary. */
  return NULL;
}

/**
 * Take note of the time at which a task was successfully fetched from the
 * queue.
 *
 * @param s The #scheduler.
 */
void scheduler_mark_last_fetch(struct scheduler *s) {

#if defined(SWIFT_DEBUG_CHECKS)
  if (s->deadlock_waiting_time_ms <= 0.f) return;

  ticks now = getticks();
  ticks last = s->last_successful_task_fetch;
  while (atomic_cas(&s->last_successful_task_fetch, last, now) != last) {
    now = getticks();
    last = s->last_successful_task_fetch;
  }
#endif
}

/**
 * Abort the run if you're stuck doing nothing for too long.
 * This function is intended to abort the mission if you're
 * deadlocked somewhere and somehow. You might get core dumps
 * this way. Alternatively, you might manually set a breakpoint
 * with gdb when this function is called.
 *
 * @param s The #scheduler.
 */
void scheduler_check_deadlock(struct scheduler *s) {

#if defined(SWIFT_DEBUG_CHECKS)
  if (s->deadlock_waiting_time_ms <= 0.f) return;

  /* Check for deadlocks only during an active execution phase. */
  if (__atomic_load_n(&s->waiting, __ATOMIC_ACQUIRE) == 0) return;
    
  /* lock_lock(&s->last_task_fetch_lock); */
  ticks now = getticks();
  ticks last = s->last_successful_task_fetch;

  if (last == 0LL) {
    /* Ensure that the first check each engine_launch doesn't fail. There is no
     * guarantee how long it will take from the point where
     * last_successful_task_fetch was reset to get to this point. A poorly
     * chosen scheduler->deadlock_waiting_time_ms may abort a big run in places
     * where there is no deadlock. Better safe than sorry, so at start-up, the
     * last successful task fetch time is marked as 0. So we just exit without
     * checking the time. */
    while (atomic_cas(&s->last_successful_task_fetch, last, now) != last) {
      now = getticks();
      last = s->last_successful_task_fetch;
    }
    return;
  }

  /* ticks on different CPUs may disagree a bit. So we may end up
   * with last > now, and consequently negative idle time, which
   * then overflows unsigned long longs and gives false positives. */
  const ticks big = max(now, last);
  const ticks small = min(now, last);
  const double idle_time = clocks_diff_ticks(big, small);

  if (idle_time > s->deadlock_waiting_time_ms) {
    message(
        "Detected what looks like a deadlock after %g ms of no new task being "
        "fetched from queues. Dumping diagnostic data.",
        idle_time);
    engine_dump_diagnostic_data(s->e);
    error("Aborting now.");
  }
#endif
}

static struct task *scheduler_steal(struct scheduler *s, int qid) {

  /* Candidate queues and their depths at the time of inspection. */
  struct {
    struct queue *q;
    uint64_t depth;
  } candidate_qs[s->nr_queues];

  int num_q_candidates = 0;

  /* Collect non-empty queues, ordered by descending depth. */
  for (int k = 0; k < s->nr_queues; k++) {
    if (k == qid) continue;

    /* Obtain the total number of pending and incoming tasks. */
    struct queue *q = &s->queues[k];
    if (q->count_incoming == 0 && q->count == 0) continue;
    const uint64_t depth = queue_work_backlog(q);

    /* Use insertion sort to order queues by depth. */
    int insertion_idx = num_q_candidates++;
    while (insertion_idx > 0 && candidate_qs[insertion_idx - 1].depth < depth) {
      candidate_qs[insertion_idx] = candidate_qs[insertion_idx - 1];
      insertion_idx--;
    }
    candidate_qs[insertion_idx].q = q;
    candidate_qs[insertion_idx].depth = depth;
  }

  /* Search the sorted queues for tasks, non-blocking. */
  for (int i = 0; i < num_q_candidates; i++) {
    TIMER_TIC
    struct task *res = queue_gettask(candidate_qs[i].q, false);
    TIMER_TOC(timer_qsteal);

    /* Return immediately if an executable task was found. */
    if (res != NULL) return res;
  }

  /* No executable tasks found in any candidate queue. */
  return NULL;
}

/* How long the watcher sleeps between attempts to get a task. */
#define scheduler_watch_sleep_ns 50000

/**
 * @brief Get a task, preferably from the given queue.
 *
 * @param s The #scheduler.
 * @param qid The ID of the preferred #queue.
 *
 * @return A pointer to a #task or @c NULL if there are no available tasks.
 */
struct task *scheduler_gettask(struct scheduler *s, int qid) {
  struct queue *my_q = &s->queues[qid];
  const bool work_stealing_enabled = s->flags & scheduler_flag_steal;

  TIMER_TIC
  struct task *res = NULL;

  /* Before processing our own queue, look for hot tasks across all queues.
   * Start with our own queue and scan cyclically to distribute contention. */
  if (work_stealing_enabled) {
    int k = qid;
    for (int i = 0; i < s->nr_queues; i++) {
      struct queue *q = &s->queues[k];
      if (atomic_load_explicit(&q->hot_count, memory_order_relaxed) != 0)
          if ((res = queue_gettask(q, false)) != NULL) break;
      if (++k == s->nr_queues) k = 0;
    }
  }

  /* Look in our own queue, without sleeping. */
  if (res == NULL) res = queue_gettask(my_q, false);
  TIMER_TOC(timer_qget);

  /* If work is outstanding in this phase, try to steal it. */
  if (res == NULL && work_stealing_enabled &&
      __atomic_load_n(&s->waiting, __ATOMIC_ACQUIRE) > 0) {

    res = scheduler_steal(s, qid);

    if (res == NULL) {
      scheduler_check_deadlock(s);  /* Debug only */

      /* Nothing to steal. Become the watcher if there is none (-1). The
       * watcher takes a short nap and then looks again. */
      int current_watcher_qid = -1;
      if (atomic_compare_exchange_strong(&s->watcher_qid, &current_watcher_qid, qid) ||
          current_watcher_qid == qid) {
        const struct timespec pause = {0, scheduler_watch_sleep_ns};
        nanosleep(&pause, NULL);
        return NULL;
      }
    }
  }

  /* Nothing found: Sleep until our queue has work or we are woken. */
  if (res == NULL) {
    TIMER_TIC2
    res = queue_gettask(my_q, true);
    TIMER_TOC2(timer_qget);
  }

  if (res != NULL) {
    /* The watcher is about to be busy, so wake an idle one. */
    if (atomic_load(&s->watcher_qid) == qid) scheduler_wake_idle_watcher(s);

    scheduler_mark_last_fetch(s);
    res->tic = getticks();
#ifdef SWIFT_DEBUG_TASKS
    res->rid = qid;
#endif
  }

  return res;
}

/**
 * @brief Initialize the #scheduler.
 *
 * @param s The #scheduler.
 * @param space The #space we are working with
 * @param nr_tasks The number of tasks to allocate initially.
 * @param nr_queues The number of queues in this scheduler.
 * @param flags The #scheduler flags.
 * @param nodeID The MPI rank
 * @param tp Parallel processing threadpool.
 */
void scheduler_init(struct scheduler *s, struct space *space, int nr_tasks,
                    int nr_queues, unsigned int flags, int nodeID,
                    struct threadpool *tp) {
  /* Init the lock. */
  lock_init(&s->lock);

  /* Initialize phase completion synchronization. */
  if (thread_wake_init(&s->phase_completion_wake_event) != 0)
    error("Failed to initialize phase completion wake.");

  /* Workers remain available until shutdown. */
  atomic_init(&s->shutdown, false);
  atomic_init(&s->watcher_qid, -1);

  /* Allocate the queues. */
  if (swift_memalign("queues", (void **)&s->queues, queue_struct_align,
                     sizeof(struct queue) * nr_queues) != 0)
    error("Failed to allocate queues.");

  /* Initialize each queue. */
  for (int k = 0; k < nr_queues; k++)
    queue_init(&s->queues[k], NULL, &s->shutdown);

  /* Allocate the final dependency array. */
  if ((s->unlocks = (struct task **)swift_malloc(
           "unlocks", sizeof(struct task *) * scheduler_init_nr_unlocks)) == NULL)
    error("Failed to allocate unlocks.");

  /* Init the unlocks. */
  s->nr_unlocks = 0;
  s->size_unlocks = scheduler_init_nr_unlocks;

  /* Allocate and initialize the per-thread dependency buffers. */
  if (swift_memalign("unlock_buffers", (void **)&s->unlock_buffers, 64,
                     sizeof(struct scheduler_unlock_buffer) * tp->num_threads) != 0)
    error("Failed to allocate per-thread unlock buffers.");

  const size_t initial_capacity = scheduler_init_nr_unlocks / tp->num_threads;
  for (int k = 0; k < tp->num_threads; k++) {
    task_ptr_array_init(&s->unlock_buffers[k].unlocks, initial_capacity);
    swift_int_array_init(&s->unlock_buffers[k].unlock_ind, initial_capacity);
  }

  /* Set the scheduler variables. */
  s->nr_queues = nr_queues;
  s->flags = flags;
  s->space = space;
  s->nodeID = nodeID;
  s->threadpool = tp;

  /* Init the tasks array. */
  s->size = 0;
  s->tasks = NULL;
  s->tasks_ind = NULL;
  s->waiting = 0;
  scheduler_reset(s, nr_tasks);

#if defined(SWIFT_DEBUG_CHECKS)
  s->e = space->e;
  s->last_successful_task_fetch = 0LL;
#endif
}

/**
 * @brief Prints the list of tasks to a file
 *
 * @param s The #scheduler
 * @param fileName Name of the file to write to
 */
void scheduler_print_tasks(const struct scheduler *s, const char *fileName) {
  const int nr_tasks = s->nr_tasks, *tid = s->tasks_ind;
  struct task *t, *tasks = s->tasks;

  FILE *file = fopen(fileName, "w");
  if (file == NULL) error("Could not create file '%s'.", fileName);

  fprintf(file, "# Rank  Name  Subname  unlocks  waits\n");

  for (int k = nr_tasks - 1; k >= 0; k--) {
    t = &tasks[tid[k]];
    if (t->skip) continue;
    fprintf(file, "%d %s %s %d %d\n", k, taskID_names[t->type],
            subtaskID_names[t->subtype], t->nr_unlock_tasks, t->wait);
  }

  fclose(file);
}

/**
 * @brief Frees up the memory allocated for this #scheduler
 *
 * @param s The #scheduler
 */
void scheduler_clean(struct scheduler *s) {
  scheduler_free_tasks(s);
  swift_free("unlocks", s->unlocks);

  /* Free the per-thread dependency buffers. */
  for (int k = 0; k < s->threadpool->num_threads; k++) {
    task_ptr_array_destroy(&s->unlock_buffers[k].unlocks);
    swift_int_array_destroy(&s->unlock_buffers[k].unlock_ind);
  }
  swift_free("unlock_buffers", s->unlock_buffers);

  for (int i = 0; i < s->nr_queues; ++i) queue_clean(&s->queues[i]);
  swift_free("queues", s->queues);
  thread_wake_destroy(&s->phase_completion_wake_event);
}

/**
 * @brief Free the task arrays allocated by this #scheduler.
 *
 * @param s The #scheduler
 */
void scheduler_free_tasks(struct scheduler *s) {

  /* Verify that each queue is empty and detach it from the task array. */
  for (int k = 0; k < s->nr_queues; k++) {
    struct queue *q = &s->queues[k];
    pthread_mutex_lock(&q->lock);

    if (q->count != 0 || q->count_incoming != 0)
      error("Unexpected computational tasks remaining in queue.");

    q->tasks = NULL;
    pthread_mutex_unlock(&q->lock);
  }

  if (s->tasks != NULL) {
    swift_free("tasks", s->tasks);
    s->tasks = NULL;
  }
  if (s->tasks_ind != NULL) {
    swift_free("tasks_ind", s->tasks_ind);
    s->tasks_ind = NULL;
  }
  if (s->tid_active != NULL) {
    swift_free("tid_active", s->tid_active);
    s->tid_active = NULL;
  }
  s->size = 0;
  s->nr_tasks = 0;
}
/**
 * @brief #threadpool_map function which runs through the task graph and
 *        gathers the time spent in the different task categories.
 *
 * @param map_data the index of tasks in this pool thread.
 * @param num_elements the number of indexes in this pool thread
 * @param extra_data The array to store the times in.
 */
void scheduler_report_task_times_mapper(void *map_data, int num_elements,
                                        void *extra_data) {

  struct task *tasks = (struct task *)map_data;
  float time_local[task_category_count] = {0};
  float *time_global = (float *)extra_data;

  /* Gather the times spent in the different task categories */
  for (int i = 0; i < num_elements; ++i) {

    const struct task *t = &tasks[i];
    const float total_time = clocks_from_ticks(t->total_ticks);
    const enum task_categories cat = task_get_category(t);
    time_local[cat] += total_time;
  }

  /* Update the global counters */
  for (int i = 0; i < task_category_count; ++i) {
    atomic_add_f(&time_global[i], time_local[i]);
  }
}

/**
 * @brief Display the time spent in the different task categories.
 *
 * @param s The #scheduler.
 * @param nr_threads The number of threads used in the engine.
 */
void scheduler_report_task_times(const struct scheduler *s,
                                 const int nr_threads) {

  const ticks tic = getticks();

  /* Total CPU time spent in engine_launch() */
  const float total_tasks_time = clocks_from_ticks(s->total_ticks) * nr_threads;

  if (total_tasks_time > 0.) {

    /* Initialise counters */
    float time[task_category_count] = {0};
    threadpool_map(s->threadpool, scheduler_report_task_times_mapper, s->tasks,
                   s->nr_tasks, sizeof(struct task), threadpool_auto_chunk_size,
                   time);

    /* Compute the dead time */
    float total_time = 0.;
    for (int i = 0; i < task_category_count; ++i) {
      total_time += time[i];
    }
    const float dead_time = total_tasks_time - total_time;

    message("*** CPU time spent in different task categories:");
    for (int i = 0; i < task_category_count; ++i) {
      message("*** %20s: %8.2f %s (%.2f %%)", task_category_names[i], time[i],
              clocks_getunit(), time[i] / total_tasks_time * 100.);
    }
    message("*** %20s: %8.2f %s (%.2f %%)", "dead time", dead_time,
            clocks_getunit(), dead_time / total_tasks_time * 100.);
    message("*** %20s: %8.2f %s (%.2f %%)", "total", total_tasks_time,
            clocks_getunit(), total_tasks_time / total_tasks_time * 100.);
  }

  /* Done. Report the time spent doing this analysis */
  message("took %.3f %s.", clocks_from_ticks(getticks() - tic),
          clocks_getunit());
}
