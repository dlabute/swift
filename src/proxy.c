/*******************************************************************************
 * This file is part of SWIFT.
 * Copyright (c) 2013 Pedro Gonnet (pedro.gonnet@durham.ac.uk)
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
#include <float.h>
#include <limits.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* MPI headers. */
#ifdef WITH_MPI
#include "smpi.h"
#include <pthread.h>
#endif

/* This object's header. */
#include "proxy.h"

/* Local headers. */
#include "cell.h"
#include "engine.h"
#include "error.h"
#include "memuse.h"
#include "space.h"
#include "threadpool.h"

struct tag_mapper_data {
  int *tags_out, *tags_in;
  int *offset_out, *offset_in;
  struct cell *space_cells;
};

#ifdef WITH_MPI

void proxy_tags_exchange_pack_mapper(void *map_data, int num_elements,
                                     void *extra_data) {

  struct cell *cells = (struct cell *)map_data;
  struct tag_mapper_data *data = (struct tag_mapper_data *)extra_data;
  int *restrict tags_out = data->tags_out;
  const int *restrict offset_out = data->offset_out;
  struct cell *space_cells = data->space_cells;
  const size_t delta = cells - space_cells;

  for (int k = 0; k < num_elements; k++) {
    if (cells[k].mpi.sendto) {
      cell_pack_tags(&cells[k], &tags_out[offset_out[k + delta]]);
    }
  }
}

void proxy_tags_exchange_unpack_mapper(void *map_data, int num_elements,
                                       void *extra_data) {

  int *restrict cids_in = (int *)map_data;
  struct tag_mapper_data *data = (struct tag_mapper_data *)extra_data;
  const int *restrict offset_in = data->offset_in;
  int *restrict tags_in = data->tags_in;
  struct cell *space_cells = data->space_cells;

  for (int k = 0; k < num_elements; k++) {
    const int cid = cids_in[k];
    cell_unpack_tags(&tags_in[offset_in[cid]], &space_cells[cid]);
  }
}

#endif

/**
 * @brief Exchange tags between nodes.
 *
 * Note that this function assumes that the cell structures have already
 * been exchanged, e.g. via #proxy_cells_exchange.
 *
 * @param proxies The list of #proxy that will send/recv tags
 * @param num_proxies The number of proxies.
 * @param s The space into which the tags will be unpacked.
 */
void proxy_tags_exchange(struct proxy *proxies, int num_proxies,
                         struct space *s) {

#ifdef WITH_MPI

  /* Run through the cells and get the size of the tags that will be sent off.
   */
  int count_out = 0;
  int *offset_out =
      (int *)swift_malloc("tags_offsets_out", s->nr_cells * sizeof(int));
  if (offset_out == NULL) error("Error allocating memory for tag offsets");

  for (int k = 0; k < s->nr_cells; k++) {
    offset_out[k] = count_out;
    if (s->cells_top[k].mpi.sendto) {
      count_out += s->cells_top[k].mpi.pcell_size;
    }
  }

  /* Run through the proxies and get the count of incoming tags. */
  int count_in = 0;
  size_t num_cells_in = 0;
  int *offset_in =
      (int *)swift_malloc("tags_offsets_in", s->nr_cells * sizeof(int));
  if (offset_in == NULL) error("Error allocating memory for tag offsets");

  for (int k = 0; k < num_proxies; k++) {
    num_cells_in += proxies[k].nr_cells_in;
    for (int j = 0; j < proxies[k].nr_cells_in; j++) {
      offset_in[proxies[k].cells_in[j] - s->cells_top] = count_in;
      count_in += proxies[k].cells_in[j]->mpi.pcell_size;
    }
  }

  /* Allocate the tags. */
  int *tags_in = NULL;
  int *tags_out = NULL;
  if (swift_memalign("tags_in", (void **)&tags_in, SWIFT_CACHE_ALIGNMENT,
                     sizeof(int) * count_in) != 0 ||
      swift_memalign("tags_out", (void **)&tags_out, SWIFT_CACHE_ALIGNMENT,
                     sizeof(int) * count_out) != 0)
    error("Failed to allocate tags buffers.");

  struct tag_mapper_data extra_data;
  extra_data.tags_out = tags_out;
  extra_data.offset_out = offset_out;
  extra_data.space_cells = s->cells_top;

  /* Pack the local tags. */
  threadpool_map(&s->e->threadpool, proxy_tags_exchange_pack_mapper,
                 s->cells_top, s->nr_cells, sizeof(struct cell),
                 threadpool_auto_chunk_size, &extra_data);

  /* Unpack incoming tags while outgoing transfers are still active. */
  SMPIBatch incoming = SMPI_BATCH_INITIALIZER;
  SMPIBatch outgoing = SMPI_BATCH_INITIALIZER;

  int *cids_in = NULL;
  if (num_cells_in > 0) {
    cids_in = malloc(num_cells_in * sizeof(*cids_in));
    if (cids_in == NULL) error("Failed to allocate incoming cell IDs.");
  }

  size_t recv_rid = 0;
  for (int k = 0; k < num_proxies; k++) {
    const struct proxy *p = &proxies[k];
    SMPIEnvelope envelope = {.peer_rank = p->nodeID, .message_context = NULL};

    for (int j = 0; j < p->nr_cells_in; j++) {
      const int cid = p->cells_in[j] - s->cells_top;
      cids_in[recv_rid++] = cid;
      envelope.message_tag = cid;
      const size_t bytes = p->cells_in[j]->mpi.pcell_size * sizeof(*tags_in);
      smpi_batch_recv(&incoming, envelope, &tags_in[offset_in[cid]], bytes);
    }

    for (int j = 0; j < p->nr_cells_out; j++) {
      const int cid = p->cells_out[j] - s->cells_top;
      envelope.message_tag = cid;
      const size_t bytes = p->cells_out[j]->mpi.pcell_size * sizeof(*tags_out);
      smpi_batch_send(&outgoing, envelope, &tags_out[offset_out[cid]], bytes);
    }
  }

  /* Unpack as soon as all incoming tags are available. */
  smpi_batch_wait(&incoming);
  if (num_cells_in > 0) {
    extra_data.tags_in = tags_in;
    extra_data.offset_in = offset_in;
    threadpool_map(&s->e->threadpool, proxy_tags_exchange_unpack_mapper,
                   cids_in, num_cells_in, sizeof(int),
                   threadpool_auto_chunk_size, &extra_data);
  }

  /* The send buffer must remain valid until the last send completes. */
  smpi_batch_wait(&outgoing);

  /* Clean up. */
  swift_free("tags_in", tags_in);
  swift_free("tags_out", tags_out);
  swift_free("tags_offsets_in", offset_in);
  swift_free("tags_offsets_out", offset_out);
  free(cids_in);

#else
  error("SWIFT was not compiled with MPI support.");
#endif
}

#ifdef WITH_MPI
struct proxy_grid_mapper_data {
  const enum grid_construction_level *info;
  const int *offsets;
  struct cell *cells;
};

/* Each incoming top-level cell owns a separate tree of subcells. */
static void proxy_grid_extra_unpack_mapper(void *map_data, int num_elements,
                                           void *extra_data) {
  const int *cids = map_data;
  const struct proxy_grid_mapper_data *data = extra_data;
  for (int k = 0; k < num_elements; ++k) {
    const int cid = cids[k];
    cell_unpack_grid_extra(&data->info[data->offsets[cid]], &data->cells[cid],
                           NULL);
  }
}
#endif

/**
 * @brief Exchange extra information about the grid construction between nodes.
 *
 * Note that this function assumes that the cell structures have already
 * been exchanged, e.g. via #proxy_cells_exchange.
 *
 * @param proxies The list of proxies exchanging grid information.
 * @param num_proxies The number of proxies.
 * @param s The space into which the tags will be unpacked.
 */
void proxy_grid_extra_exchange(struct proxy *proxies, int num_proxies,
                               struct space *s) {
#ifdef WITH_MPI

  ticks tic2 = getticks();

  /* Run through the cells and get the size of the info that will be sent off.
   */
  int count_out = 0;
  int *offset_out =
      (int *)swift_malloc("info_offsets_out", s->nr_cells * sizeof(int));
  if (offset_out == NULL) error("Error allocating memory for info offsets");

  for (int k = 0; k < s->nr_cells; k++) {
    offset_out[k] = count_out;
    if (s->cells_top[k].mpi.sendto) {
      count_out += s->cells_top[k].mpi.pcell_size;
    }
  }

  /* Run through the proxies and get the count of incoming info. */
  int count_in = 0;
  size_t num_cells_in = 0;
  int *offset_in =
      (int *)swift_malloc("info_offsets_in", s->nr_cells * sizeof(int));
  if (offset_in == NULL) error("Error allocating memory for info offsets");

  for (int k = 0; k < num_proxies; k++) {
    num_cells_in += proxies[k].nr_cells_in;
    for (int j = 0; j < proxies[k].nr_cells_in; j++) {
      offset_in[proxies[k].cells_in[j] - s->cells_top] = count_in;
      count_in += proxies[k].cells_in[j]->mpi.pcell_size;
    }
  }

  /* Allocate the grid construction levels. */
  enum grid_construction_level *extra_info_in = NULL;
  enum grid_construction_level *extra_info_out = NULL;
  if (swift_memalign("extra_info_in", (void **)&extra_info_in,
                     SWIFT_CACHE_ALIGNMENT,
                     sizeof(enum grid_construction_level) * count_in) != 0 ||
      swift_memalign("extra_info_out", (void **)&extra_info_out,
                     SWIFT_CACHE_ALIGNMENT,
                     sizeof(enum grid_construction_level) * count_out) != 0)
    error("Failed to allocate extra info buffers.");

  /* Pack the local grid info. */
  for (int k = 0; k < s->nr_cells; k++) {
    if (s->cells_top[k].mpi.sendto) {
      cell_pack_grid_extra(&s->cells_top[k], &extra_info_out[offset_out[k]]);
    }
  }

  if (s->e->verbose)
    message("Cell pack grid extra took %.3f %s.",
            clocks_from_ticks(getticks() - tic2), clocks_getunit());

  /* Both directions must complete before the thread pool starts unpacking. */
  SMPIBatch batch = SMPI_BATCH_INITIALIZER;
  int *cids_in = NULL;
  if (num_cells_in > 0) {
    cids_in = malloc(num_cells_in * sizeof(*cids_in));
    if (cids_in == NULL) error("Failed to allocate incoming grid cell IDs.");
  }

  size_t recv_rid = 0;
  for (int k = 0; k < num_proxies; ++k) {
    const struct proxy *p = &proxies[k];
    SMPIEnvelope envelope = {.peer_rank = p->nodeID, .message_context = NULL};

    for (int j = 0; j < p->nr_cells_in; ++j) {
      const int cid = p->cells_in[j] - s->cells_top;
      cids_in[recv_rid++] = cid;
      envelope.message_tag = cid;
      const size_t bytes =
          p->cells_in[j]->mpi.pcell_size * sizeof(*extra_info_in);
      smpi_batch_recv(&batch, envelope, &extra_info_in[offset_in[cid]], bytes);
    }

    for (int j = 0; j < p->nr_cells_out; ++j) {
      const int cid = p->cells_out[j] - s->cells_top;
      envelope.message_tag = cid;
      const size_t bytes =
          p->cells_out[j]->mpi.pcell_size * sizeof(*extra_info_out);
      smpi_batch_send(&batch, envelope, &extra_info_out[offset_out[cid]],
                      bytes);
    }
  }

  smpi_batch_wait(&batch);

  tic2 = getticks();
  if (num_cells_in > 0) {
    struct proxy_grid_mapper_data data = {
        .info = extra_info_in, .offsets = offset_in, .cells = s->cells_top};
    threadpool_map(&s->e->threadpool, proxy_grid_extra_unpack_mapper, cids_in,
                   num_cells_in, sizeof(*cids_in), threadpool_auto_chunk_size,
                   &data);
  }

  if (s->e->verbose)
    message("Cell unpack grid extra took %.3f %s.",
            clocks_from_ticks(getticks() - tic2), clocks_getunit());

  /* Clean up. */
  swift_free("extra_info_in", extra_info_in);
  swift_free("extra_info_out", extra_info_out);
  swift_free("info_offsets_in", offset_in);
  swift_free("info_offsets_out", offset_out);
  free(cids_in);

#else
  error("SWIFT was not compiled with MPI support.");
#endif
}

#ifdef WITH_MPI

void proxy_cells_count_mapper(void *map_data, int num_elements,
                              void *extra_data) {
  struct cell *cells = (struct cell *)map_data;

  for (int k = 0; k < num_elements; k++) {
    if (cells[k].mpi.sendto)
      cells[k].mpi.pcell_size = cell_get_tree_size(&cells[k]);
  }
}

struct pack_mapper_data {
  struct space *s;
  int *offset;
  struct pcell *pcells;
  int with_gravity;
};

void proxy_cells_pack_mapper(void *map_data, int num_elements,
                             void *extra_data) {
  struct cell *cells = (struct cell *)map_data;
  struct pack_mapper_data *data = (struct pack_mapper_data *)extra_data;

  for (int k = 0; k < num_elements; k++) {
    if (cells[k].mpi.sendto) {
      ptrdiff_t ind = &cells[k] - data->s->cells_top;
      cells[k].mpi.pcell = &data->pcells[data->offset[ind]];
      cell_pack(&cells[k], cells[k].mpi.pcell, data->with_gravity);
    }
  }
}

/* Gather each proxy's packed trees into a contiguous send buffer. */
static void proxy_cells_gather_mapper(void *map_data, int num_elements,
                                      void *extra_data) {
  struct proxy *proxies = map_data;
  (void)extra_data;

  for (int k = 0; k < num_elements; ++k) {
    struct proxy *p = &proxies[k];
    if (p->nr_cells_out == 0) continue;

    const size_t length = sizeof(struct pcell) * p->size_pcells_out;
    if (swift_memalign("pcells_out", (void **)&p->pcells_out,
                       SWIFT_STRUCT_ALIGNMENT, length) != 0)
      error("Failed to allocate pcell_out buffer.");

    for (int j = 0, offset = 0; j < p->nr_cells_out; ++j) {
      const struct cell *c = p->cells_out[j];
      memcpy(&p->pcells_out[offset], c->mpi.pcell,
             sizeof(struct pcell) * c->mpi.pcell_size);
      offset += c->mpi.pcell_size;
    }
  }
}

#endif  // WITH_MPI

/**
 * @brief Exchange the cell structures with all proxies.
 *
 * @param proxies The list of #proxy that will send/recv cells.
 * @param num_proxies The number of proxies.
 * @param s The space into which the particles will be unpacked.
 * @param with_gravity Are we running with gravity and hence need
 *      to exchange multipoles?
 */
void proxy_cells_exchange(struct proxy *proxies, int num_proxies,
                          struct space *s, const int with_gravity) {

#ifdef WITH_MPI

  /* All ranks create the context, including those without proxies. */
  static SMPIMessageContext context = NULL;
  if (context == NULL) context = smpi_create_message_context();
  SMPIBatch batch = SMPI_BATCH_INITIALIZER;

  ticks tic2 = getticks();

  /* Run through the cells and get the size of the ones that will be sent off.
   */
  threadpool_map(&s->e->threadpool, proxy_cells_count_mapper, s->cells_top,
                 s->nr_cells, sizeof(struct cell), threadpool_auto_chunk_size,
                 /*extra_data=*/NULL);
  int count_out = 0;
  int *offset =
      (int *)swift_malloc("proxy_cell_offset", s->nr_cells * sizeof(int));
  if (offset == NULL) error("Error allocating memory for proxy cell offsets");

  for (int k = 0; k < s->nr_cells; k++) {
    offset[k] = count_out;
    if (s->cells_top[k].mpi.sendto) {
      const int n = s->cells_top[k].mpi.pcell_size;
      if (n <= 0 || n > INT_MAX - count_out)
        error("Invalid packed cell count for cell %d.", k);
      count_out += n;
    }
  }

  /* Exchange counts while the workers pack the trees. */
  for (int k = 0; k < num_proxies; ++k) {
    struct proxy *p = &proxies[k];
    const SMPIEnvelope envelope = {.peer_rank = p->nodeID,
                                   .message_tag = proxy_tag_count,
                                   .message_context = context};
    if (p->nr_cells_in > 0) {
      smpi_batch_recv(&batch, envelope, &p->size_pcells_in,
                      sizeof(p->size_pcells_in));
    }
    if (p->nr_cells_out > 0) {
      int count = 0;
      for (int j = 0; j < p->nr_cells_out; ++j) {
        const int n = p->cells_out[j]->mpi.pcell_size;
        if (n <= 0 || n > INT_MAX - count)
          error("Invalid packed cell count for rank %d.", p->nodeID);
        count += n;
      }
      p->size_pcells_out = count;
      smpi_batch_send(&batch, envelope, &p->size_pcells_out,
                      sizeof(p->size_pcells_out));
    }
  }

  if (s->e->verbose)
    message("Counting cells to send took %.3f %s.",
            clocks_from_ticks(getticks() - tic2), clocks_getunit());

  /* Allocate the pcells. */
  struct pcell *pcells = NULL;
  if (count_out > 0 &&
      swift_memalign("pcells", (void **)&pcells, SWIFT_CACHE_ALIGNMENT,
                     sizeof(struct pcell) * count_out) != 0)
    error("Failed to allocate pcell buffer.");

  tic2 = getticks();

  /* Pack the cells. */
  struct pack_mapper_data data = {s, offset, pcells, with_gravity};
  threadpool_map(&s->e->threadpool, proxy_cells_pack_mapper, s->cells_top,
                 s->nr_cells, sizeof(struct cell), threadpool_auto_chunk_size,
                 &data);

  if (s->e->verbose)
    message("Packing cells took %.3f %s.", clocks_from_ticks(getticks() - tic2),
            clocks_getunit());

  smpi_batch_wait(&batch);

  if (num_proxies > 0)
    threadpool_map(&s->e->threadpool, proxy_cells_gather_mapper, proxies,
                   num_proxies, sizeof(struct proxy),
                   threadpool_auto_chunk_size, /*extra_data=*/NULL);

  /* Allocate incoming buffers and exchange the packed trees. */
  for (int k = 0; k < num_proxies; ++k) {
    struct proxy *p = &proxies[k];
    const SMPIEnvelope envelope = {.peer_rank = p->nodeID,
                                   .message_tag = proxy_tag_cells,
                                   .message_context = context};
    if (p->nr_cells_in > 0) {
      if (p->size_pcells_in < p->nr_cells_in)
        error("Invalid packed cell count from rank %d.", p->nodeID);
      const size_t bytes = sizeof(struct pcell) * p->size_pcells_in;
      if (swift_memalign("pcells_in", (void **)&p->pcells_in,
                         SWIFT_STRUCT_ALIGNMENT, bytes) != 0)
        error("Failed to allocate pcell_in buffer.");
      smpi_batch_recv(&batch, envelope, p->pcells_in, bytes);
    }
    if (p->nr_cells_out > 0) {
      const size_t bytes = sizeof(struct pcell) * p->size_pcells_out;
      smpi_batch_send(&batch, envelope, p->pcells_out, bytes);
    }
  }
  smpi_batch_wait(&batch);

  tic2 = getticks();
  for (int k = 0; k < num_proxies; ++k) {
    struct proxy *p = &proxies[k];
    if (p->nr_cells_in == 0) continue;
    int count = 0;
    for (int j = 0; j < p->nr_cells_in; ++j) {
      if (count >= p->size_pcells_in)
        error("Missing packed cells from rank %d.", p->nodeID);
      count +=
          cell_unpack(&p->pcells_in[count], p->cells_in[j], s, with_gravity);
    }
    if (count != p->size_pcells_in)
      error("Inconsistent packed cell count from rank %d.", p->nodeID);
  }

  if (s->e->verbose)
    message("Un-packing cells took %.3f %s.",
            clocks_from_ticks(getticks() - tic2), clocks_getunit());

  /* Clean up. */
  if (pcells != NULL) swift_free("pcells", pcells);
  swift_free("proxy_cell_offset", offset);
  for (int k = 0; k < num_proxies; k++) {
    if (proxies[k].pcells_in != NULL)
      swift_free("pcells_in", proxies[k].pcells_in);
    if (proxies[k].pcells_out != NULL)
      swift_free("pcells_out", proxies[k].pcells_out);
    proxies[k].pcells_in = NULL;
    proxies[k].pcells_out = NULL;
  }

#else
  error("SWIFT was not compiled with MPI support.");
#endif
}

/**
 * @brief Add a cell to the given proxy's input list.
 *
 * @param p The #proxy.
 * @param c The #cell.
 * @param type Why is this cell in the proxy (hdro, gravity, ...) ?
 */
void proxy_addcell_in(struct proxy *p, struct cell *c, int type) {

  if (type == proxy_cell_type_none) error("Invalid type for proxy");

  /* Check if the cell is already registered with the proxy. */
  for (int k = 0; k < p->nr_cells_in; k++)
    if (p->cells_in[k] == c) {

      /* Update the type */
      p->cells_in_type[k] |= type;
      return;
    }

  /* Do we need to grow the number of in cells? */
  if (p->nr_cells_in == p->size_cells_in) {

    p->size_cells_in *= proxy_buffgrow;

    struct cell **temp_cell;
    if ((temp_cell = (struct cell **)swift_malloc(
             "cells_in", sizeof(struct cell *) * p->size_cells_in)) == NULL)
      error("Failed to allocate incoming cell list.");
    memcpy(temp_cell, p->cells_in, sizeof(struct cell *) * p->nr_cells_in);
    swift_free("cells_in", p->cells_in);
    p->cells_in = temp_cell;

    int *temp_type;
    if ((temp_type = (int *)swift_malloc(
             "cells_in_type", sizeof(int) * p->size_cells_in)) == NULL)
      error("Failed to allocate incoming cell type list.");
    memcpy(temp_type, p->cells_in_type, sizeof(int) * p->nr_cells_in);
    swift_free("cells_in_type", p->cells_in_type);
    p->cells_in_type = temp_type;
  }

  /* Add the cell. */
  p->cells_in[p->nr_cells_in] = c;
  p->cells_in_type[p->nr_cells_in] = type;
  p->nr_cells_in += 1;
}

/**
 * @brief Add a cell to the given proxy's output list.
 *
 * @param p The #proxy.
 * @param c The #cell.
 * @param type Why is this cell in the proxy (hdro, gravity, ...) ?
 */
void proxy_addcell_out(struct proxy *p, struct cell *c, int type) {

  if (type == proxy_cell_type_none) error("Invalid type for proxy");

  /* Check if the cell is already registered with the proxy. */
  for (int k = 0; k < p->nr_cells_out; k++)
    if (p->cells_out[k] == c) {

      /* Update the type */
      p->cells_out_type[k] |= type;
      return;
    }

  /* Do we need to grow the number of out cells? */
  if (p->nr_cells_out == p->size_cells_out) {
    p->size_cells_out *= proxy_buffgrow;

    struct cell **temp_cell;
    if ((temp_cell = (struct cell **)swift_malloc(
             "cells_out", sizeof(struct cell *) * p->size_cells_out)) == NULL)
      error("Failed to allocate outgoing cell list.");
    memcpy(temp_cell, p->cells_out, sizeof(struct cell *) * p->nr_cells_out);
    swift_free("cells_out", p->cells_out);
    p->cells_out = temp_cell;

    int *temp_type;
    if ((temp_type = (int *)swift_malloc(
             "cells_out_type", sizeof(int) * p->size_cells_out)) == NULL)
      error("Failed to allocate outgoing cell type list.");
    memcpy(temp_type, p->cells_out_type, sizeof(int) * p->nr_cells_out);
    swift_free("cells_out_type", p->cells_out_type);
    p->cells_out_type = temp_type;
  }

  /* Add the cell. */
  p->cells_out[p->nr_cells_out] = c;
  p->cells_out_type[p->nr_cells_out] = type;
  p->nr_cells_out += 1;
}

#ifdef WITH_MPI

/* Gas particles have two buffers but share a single count. */
static int proxy_parts_messages(const int *counts) {
  int messages = 2 * (counts[0] > 0);
  for (int i = 1; i < PROXY_EXCHANGE_NUMBER_PARTICLE_TYPES; ++i)
    messages += counts[i] > 0;
  return messages;
}

/* Publish a proxy only when the engine can read the whole set of buffers. */
static void proxy_parts_received(void *data, size_t length, void *cb_data) {
  (void)length;
  struct proxy *p = cb_data;

  struct proxy_parts_exchange *exchange = p->exchange;
  pthread_mutex_lock(&exchange->lock);
  if (--p->pending_receives == 0) {
    struct proxy **head =
        data == p->buff_in ? &exchange->counts : &exchange->particles;
    p->next_ready = *head;
    *head = p;
    pthread_cond_signal(&exchange->ready);
  }
  pthread_mutex_unlock(&exchange->lock);
}

static struct proxy *proxy_parts_wait(struct proxy_parts_exchange *exchange,
                                      struct proxy **head) {
  pthread_mutex_lock(&exchange->lock);
  while (*head == NULL) pthread_cond_wait(&exchange->ready, &exchange->lock);
  struct proxy *p = *head;
  *head = p->next_ready;
  p->next_ready = NULL;
  pthread_mutex_unlock(&exchange->lock);
  return p;
}

static void proxy_parts_send(struct proxy *p, int tag, void *buffer,
                             size_t bytes) {
  const SMPIEnvelope envelope = {
      .peer_rank = p->nodeID,
      .message_tag = p->mynodeID * proxy_tag_shift + tag,
      .message_context = NULL};
  smpi_batch_send(&p->exchange->sends, envelope, buffer, bytes);
}

static void proxy_parts_recv(struct proxy *p, int tag, void *buffer,
                             size_t bytes) {
  const SMPIEnvelope envelope = {
      .peer_rank = p->nodeID,
      .message_tag = p->nodeID * proxy_tag_shift + tag,
      .message_context = NULL};
  smpi_recv(envelope, buffer, bytes, proxy_parts_received, p);
}

static void proxy_parts_launch(struct proxy *p) {
  /* Pack the outgoing counts. */
  p->buff_out[0] = p->nr_parts_out;
  p->buff_out[1] = p->nr_gparts_out;
  p->buff_out[2] = p->nr_sparts_out;
  p->buff_out[3] = p->nr_bparts_out;
  p->buff_out[4] = p->nr_sinks_out;

  p->pending_receives = 1;
  proxy_parts_recv(p, proxy_tag_count, p->buff_in, sizeof(p->buff_in));

#ifdef SWIFT_DEBUG_CHECKS_VERBOSE
  message("Number of particles out [%i , %i, %i, %i, %i]", p->nr_parts_out,
          p->nr_gparts_out, p->nr_sparts_out, p->nr_bparts_out,
          p->nr_sinks_out);
#endif /* SWIFT_DEBUG_CHECKS_VERBOSE */

  proxy_parts_send(p, proxy_tag_count, p->buff_out, sizeof(p->buff_out));
#ifdef SWIFT_DEBUG_CHECKS_VERBOSE
  message("isent particle counts [%i, %i, %i, %i, %i] from node %i to node %i.",
          p->buff_out[0], p->buff_out[1], p->buff_out[2], p->buff_out[3],
          p->buff_out[4], p->mynodeID, p->nodeID);
  fflush(stdout);
#endif /* SWIFT_DEBUG_CHECKS_VERBOSE */

  /* Send the particle buffers. */
  if (p->nr_parts_out > 0) {
    proxy_parts_send(p, proxy_tag_parts, p->parts_out,
                     sizeof(*p->parts_out) * p->nr_parts_out);
    proxy_parts_send(p, proxy_tag_xparts, p->xparts_out,
                     sizeof(*p->xparts_out) * p->nr_parts_out);
#ifdef SWIFT_DEBUG_CHECKS_VERBOSE
    message("isent particle data (%i) to node %i.", p->nr_parts_out, p->nodeID);
    fflush(stdout);
    for (int k = 0; k < p->nr_parts_out; k++)
      message("sending particle %lli, x=[%.3e %.3e %.3e], h=%.3e, to node %i.",
              p->parts_out[k].id, p->parts_out[k].x[0], p->parts_out[k].x[1],
              p->parts_out[k].x[2], p->parts_out[k].h, p->nodeID);
#endif /* SWIFT_DEBUG_CHECKS_VERBOSE */
  }
  if (p->nr_gparts_out > 0) {
    proxy_parts_send(p, proxy_tag_gparts, p->gparts_out,
                     sizeof(*p->gparts_out) * p->nr_gparts_out);
#ifdef SWIFT_DEBUG_CHECKS_VERBOSE
    message("isent gpart data (%i) to node %i.", p->nr_gparts_out, p->nodeID);
    fflush(stdout);
    for (int k = 0; k < p->nr_gparts_out; k++)
      message("sending gpart %lli, x=[%.3e %.3e %.3e], to node %i.",
              p->gparts_out[k].id_or_neg_offset, p->gparts_out[k].x[0],
              p->gparts_out[k].x[1], p->gparts_out[k].x[2], p->nodeID);
#endif /* SWIFT_DEBUG_CHECKS_VERBOSE */
  }

  if (p->nr_sparts_out > 0) {
    proxy_parts_send(p, proxy_tag_sparts, p->sparts_out,
                     sizeof(*p->sparts_out) * p->nr_sparts_out);
#ifdef SWIFT_DEBUG_CHECKS_VERBOSE
    message("isent spart data (%i) to node %i.", p->nr_sparts_out, p->nodeID);
    fflush(stdout);
    for (int k = 0; k < p->nr_sparts_out; k++)
      message("sending spart %lli, x=[%.3e %.3e %.3e], h=%.3e, to node %i.",
              p->sparts_out[k].id, p->sparts_out[k].x[0], p->sparts_out[k].x[1],
              p->sparts_out[k].x[2], p->sparts_out[k].h, p->nodeID);
#endif /* SWIFT_DEBUG_CHECKS_VERBOSE */
  }
  if (p->nr_bparts_out > 0) {
    proxy_parts_send(p, proxy_tag_bparts, p->bparts_out,
                     sizeof(*p->bparts_out) * p->nr_bparts_out);
#ifdef SWIFT_DEBUG_CHECKS_VERBOSE
    message("isent bpart data (%i) to node %i.", p->nr_bparts_out, p->nodeID);
    fflush(stdout);
    for (int k = 0; k < p->nr_bparts_out; k++)
      message("sending bpart %lli, x=[%.3e %.3e %.3e], h=%.3e, to node %i.",
              p->bparts_out[k].id, p->bparts_out[k].x[0], p->bparts_out[k].x[1],
              p->bparts_out[k].x[2], p->bparts_out[k].h, p->nodeID);
#endif /* SWIFT_DEBUG_CHECKS_VERBOSE */
  }
  if (p->nr_sinks_out > 0) {
    proxy_parts_send(p, proxy_tag_sinks, p->sinks_out,
                     sizeof(*p->sinks_out) * p->nr_sinks_out);
#ifdef SWIFT_DEBUG_CHECKS_VERBOSE
    message("isent sink data (%i) to node %i.", p->nr_sinks_out, p->nodeID);
    fflush(stdout);
    for (int k = 0; k < p->nr_sinks_out; k++)
      message("sending sinks %lli, x=[%.3e %.3e %.3e], h=%.3e, to node %i.",
              p->sinks_out[k].id, p->sinks_out[k].x[0], p->sinks_out[k].x[1],
              p->sinks_out[k].x[2], p->sinks_out[k].h, p->nodeID);
#endif /* SWIFT_DEBUG_CHECKS_VERBOSE */
  }
}

static void proxy_parts_post_receives(struct proxy *p) {
  /* Unpack the incoming particle counts. */
  p->nr_parts_in = p->buff_in[0];
  p->nr_gparts_in = p->buff_in[1];
  p->nr_sparts_in = p->buff_in[2];
  p->nr_bparts_in = p->buff_in[3];
  p->nr_sinks_in = p->buff_in[4];

  /* Is there enough space in the buffers? */
  if (p->nr_parts_in > p->size_parts_in) {
    do {
      p->size_parts_in *= proxy_buffgrow;
    } while (p->nr_parts_in > p->size_parts_in);
    swift_free("parts_in", p->parts_in);
    swift_free("xparts_in", p->xparts_in);
    if ((p->parts_in = (struct part *)swift_malloc(
             "parts_in", sizeof(struct part) * p->size_parts_in)) == NULL ||
        (p->xparts_in = (struct xpart *)swift_malloc(
             "xparts_in", sizeof(struct xpart) * p->size_parts_in)) == NULL)
      error("Failed to re-allocate parts_in buffers.");
  }
  if (p->nr_gparts_in > p->size_gparts_in) {
    do {
      p->size_gparts_in *= proxy_buffgrow;
    } while (p->nr_gparts_in > p->size_gparts_in);
    swift_free("gparts_in", p->gparts_in);
    if ((p->gparts_in = (struct gpart *)swift_malloc(
             "gparts_in", sizeof(struct gpart) * p->size_gparts_in)) == NULL)
      error("Failed to re-allocate gparts_in buffers.");
  }
  if (p->nr_sparts_in > p->size_sparts_in) {
    do {
      p->size_sparts_in *= proxy_buffgrow;
    } while (p->nr_sparts_in > p->size_sparts_in);
    swift_free("sparts_in", p->sparts_in);
    if ((p->sparts_in = (struct spart *)swift_malloc(
             "sparts_in", sizeof(struct spart) * p->size_sparts_in)) == NULL)
      error("Failed to re-allocate sparts_in buffers.");
  }
  if (p->nr_bparts_in > p->size_bparts_in) {
    do {
      p->size_bparts_in *= proxy_buffgrow;
    } while (p->nr_bparts_in > p->size_bparts_in);
    swift_free("bparts_in", p->bparts_in);
    if ((p->bparts_in = (struct bpart *)swift_malloc(
             "bparts_in", sizeof(struct bpart) * p->size_bparts_in)) == NULL)
      error("Failed to re-allocate bparts_in buffers.");
  }
  if (p->nr_sinks_in > p->size_sinks_in) {
    do {
      p->size_sinks_in *= proxy_buffgrow;
    } while (p->nr_sinks_in > p->size_sinks_in);
    swift_free("sinks_in", p->sinks_in);
    if ((p->sinks_in = (struct sink *)swift_malloc(
             "sinks_in", sizeof(struct sink) * p->size_sinks_in)) == NULL)
      error("Failed to re-allocate sinks_in buffers.");
  }

  p->pending_receives = proxy_parts_messages(p->buff_in);
  if (p->pending_receives == 0) {
    p->exchange = NULL;
    return;
  }
  ++p->exchange->remaining;
  if (p->nr_parts_in > 0) {
    proxy_parts_recv(p, proxy_tag_parts, p->parts_in,
                     sizeof(*p->parts_in) * p->nr_parts_in);
    proxy_parts_recv(p, proxy_tag_xparts, p->xparts_in,
                     sizeof(*p->xparts_in) * p->nr_parts_in);
  }
  if (p->nr_gparts_in > 0) {
    proxy_parts_recv(p, proxy_tag_gparts, p->gparts_in,
                     sizeof(*p->gparts_in) * p->nr_gparts_in);
  }
  if (p->nr_sparts_in > 0) {
    proxy_parts_recv(p, proxy_tag_sparts, p->sparts_in,
                     sizeof(*p->sparts_in) * p->nr_sparts_in);
  }
  if (p->nr_bparts_in > 0) {
    proxy_parts_recv(p, proxy_tag_bparts, p->bparts_in,
                     sizeof(*p->bparts_in) * p->nr_bparts_in);
  }
  if (p->nr_sinks_in > 0) {
    proxy_parts_recv(p, proxy_tag_sinks, p->sinks_in,
                     sizeof(*p->sinks_in) * p->nr_sinks_in);
  }
}

/* Launch all sends and post each proxy's receives as its counts arrive. */
void proxy_parts_exchange_start(struct proxy_parts_exchange *exchange,
                                struct proxy *proxies, int num_proxies) {
  if (pthread_mutex_init(&exchange->lock, NULL) != 0 ||
      pthread_cond_init(&exchange->ready, NULL) != 0)
    error("Failed to initialize the particle exchange.");
  exchange->counts = exchange->particles = NULL;
  exchange->remaining = 0;
  for (int k = 0; k < num_proxies; ++k) {
    proxies[k].exchange = exchange;
    proxy_parts_launch(&proxies[k]);
  }
  for (int k = 0; k < num_proxies; ++k) {
    struct proxy *p = proxy_parts_wait(exchange, &exchange->counts);
    proxy_parts_post_receives(p);
  }
}

/* Return the next nonempty proxy, or NULL after the last one. */
struct proxy *proxy_parts_exchange_next(struct proxy_parts_exchange *exchange) {
  if (exchange->remaining == 0) return NULL;
  --exchange->remaining;
  struct proxy *p = proxy_parts_wait(exchange, &exchange->particles);
  p->exchange = NULL;
#ifdef SWIFT_DEBUG_CHECKS_VERBOSE
  if (p->nr_parts_in > 0) {
    message("received particle data (%i) from node %i.", p->nr_parts_in,
            p->nodeID);
    fflush(stdout);
    for (int k = 0; k < p->nr_parts_in; k++)
      message("receiving parts %lli, x=[%.3e %.3e %.3e], h=%.3e, from node %i.",
              p->parts_in[k].id, p->parts_in[k].x[0], p->parts_in[k].x[1],
              p->parts_in[k].x[2], p->parts_in[k].h, p->nodeID);
  }
  if (p->nr_gparts_in > 0) {
    message("received gpart data (%i) from node %i.", p->nr_gparts_in,
            p->nodeID);
    fflush(stdout);
    for (int k = 0; k < p->nr_gparts_in; k++)
      message("receiving gparts %lli, x=[%.3e %.3e %.3e], from node %i.",
              p->gparts_in[k].id_or_neg_offset, p->gparts_in[k].x[0],
              p->gparts_in[k].x[1], p->gparts_in[k].x[2], p->nodeID);
  }
  if (p->nr_sparts_in > 0) {
    message("received spart data (%i) from node %i.", p->nr_sparts_in,
            p->nodeID);
    fflush(stdout);
    for (int k = 0; k < p->nr_sparts_in; k++)
      message(
          "receiving sparts %lli, x=[%.3e %.3e %.3e], h=%.3e, from node %i.",
          p->sparts_in[k].id, p->sparts_in[k].x[0], p->sparts_in[k].x[1],
          p->sparts_in[k].x[2], p->sparts_in[k].h, p->nodeID);
  }
  if (p->nr_bparts_in > 0) {
    message("received bpart data (%i) from node %i.", p->nr_bparts_in,
            p->nodeID);
    fflush(stdout);
    for (int k = 0; k < p->nr_bparts_in; k++)
      message(
          "receiving bparts %lli, x=[%.3e %.3e %.3e], h=%.3e, from node %i.",
          p->bparts_in[k].id, p->bparts_in[k].x[0], p->bparts_in[k].x[1],
          p->bparts_in[k].x[2], p->bparts_in[k].h, p->nodeID);
  }
  if (p->nr_sinks_in > 0) {
    message("received sink data (%i) from node %i.", p->nr_sinks_in, p->nodeID);
    fflush(stdout);
    for (int k = 0; k < p->nr_sinks_in; k++)
      message("receiving sinks %lli, x=[%.3e %.3e %.3e], h=%.3e, from node %i.",
              p->sinks_in[k].id, p->sinks_in[k].x[0], p->sinks_in[k].x[1],
              p->sinks_in[k].x[2], p->sinks_in[k].h, p->nodeID);
  }
#endif
  return p;
}

/* Drain sends after the engine has consumed all incoming particles. */
void proxy_parts_exchange_finish(struct proxy_parts_exchange *exchange) {
  smpi_batch_wait(&exchange->sends);
  pthread_cond_destroy(&exchange->ready);
  pthread_mutex_destroy(&exchange->lock);
}
#endif /* WITH_MPI */

/**
 * @brief Load parts onto a proxy for exchange.
 *
 * @param p The #proxy.
 * @param parts Pointer to an array of #part to send.
 * @param xparts Pointer to an array of #xpart to send.
 * @param N The number of parts.
 */
void proxy_parts_load(struct proxy *p, const struct part *parts,
                      const struct xpart *xparts, int N) {

  /* Is there enough space in the buffer? */
  if (p->nr_parts_out + N > p->size_parts_out) {
    do {
      p->size_parts_out *= proxy_buffgrow;
    } while (p->nr_parts_out + N > p->size_parts_out);
    struct part *tp = NULL;
    struct xpart *txp = NULL;
    if ((tp = (struct part *)swift_malloc(
             "parts_out", sizeof(struct part) * p->size_parts_out)) == NULL ||
        (txp = (struct xpart *)swift_malloc(
             "xparts_out", sizeof(struct xpart) * p->size_parts_out)) == NULL)
      error("Failed to re-allocate parts_out buffers.");
    memcpy(tp, p->parts_out, sizeof(struct part) * p->nr_parts_out);
    memcpy(txp, p->xparts_out, sizeof(struct xpart) * p->nr_parts_out);
    swift_free("parts_out", p->parts_out);
    swift_free("xparts_out", p->xparts_out);
    p->parts_out = tp;
    p->xparts_out = txp;
  }

  /* Copy the parts and xparts data to the buffer. */
  memcpy(&p->parts_out[p->nr_parts_out], parts, sizeof(struct part) * N);
  memcpy(&p->xparts_out[p->nr_parts_out], xparts, sizeof(struct xpart) * N);

  /* Increase the counters. */
  p->nr_parts_out += N;
}

/**
 * @brief Load gparts onto a proxy for exchange.
 *
 * @param p The #proxy.
 * @param gparts Pointer to an array of #gpart to send.
 * @param N The number of gparts.
 */
void proxy_gparts_load(struct proxy *p, const struct gpart *gparts, int N) {

  /* Is there enough space in the buffer? */
  if (p->nr_gparts_out + N > p->size_gparts_out) {
    do {
      p->size_gparts_out *= proxy_buffgrow;
    } while (p->nr_gparts_out + N > p->size_gparts_out);
    struct gpart *tp;
    if ((tp = (struct gpart *)swift_malloc(
             "gparts_out", sizeof(struct gpart) * p->size_gparts_out)) == NULL)
      error("Failed to re-allocate gparts_out buffers.");
    memcpy(tp, p->gparts_out, sizeof(struct gpart) * p->nr_gparts_out);
    swift_free("gparts_out", p->gparts_out);
    p->gparts_out = tp;
  }

  /* Copy the parts and xparts data to the buffer. */
  memcpy(&p->gparts_out[p->nr_gparts_out], gparts, sizeof(struct gpart) * N);

  /* Increase the counters. */
  p->nr_gparts_out += N;
}

/**
 * @brief Load sparts onto a proxy for exchange.
 *
 * @param p The #proxy.
 * @param sparts Pointer to an array of #spart to send.
 * @param N The number of sparts.
 */
void proxy_sparts_load(struct proxy *p, const struct spart *sparts, int N) {

  /* Is there enough space in the buffer? */
  if (p->nr_sparts_out + N > p->size_sparts_out) {
    do {
      p->size_sparts_out *= proxy_buffgrow;
    } while (p->nr_sparts_out + N > p->size_sparts_out);
    struct spart *tp;
    if ((tp = (struct spart *)swift_malloc(
             "sparts_out", sizeof(struct spart) * p->size_sparts_out)) == NULL)
      error("Failed to re-allocate sparts_out buffers.");
    memcpy(tp, p->sparts_out, sizeof(struct spart) * p->nr_sparts_out);
    swift_free("sparts_out", p->sparts_out);
    p->sparts_out = tp;
  }

  /* Copy the parts and xparts data to the buffer. */
  memcpy(&p->sparts_out[p->nr_sparts_out], sparts, sizeof(struct spart) * N);

  /* Increase the counters. */
  p->nr_sparts_out += N;
}

/**
 * @brief Load bparts onto a proxy for exchange.
 *
 * @param p The #proxy.
 * @param bparts Pointer to an array of #bpart to send.
 * @param N The number of bparts.
 */
void proxy_bparts_load(struct proxy *p, const struct bpart *bparts, int N) {

  /* Is there enough space in the buffer? */
  if (p->nr_bparts_out + N > p->size_bparts_out) {
    do {
      p->size_bparts_out *= proxy_buffgrow;
    } while (p->nr_bparts_out + N > p->size_bparts_out);
    struct bpart *tp;
    if ((tp = (struct bpart *)swift_malloc(
             "bparts_out", sizeof(struct bpart) * p->size_bparts_out)) == NULL)
      error("Failed to re-allocate bparts_out buffers.");
    memcpy(tp, p->bparts_out, sizeof(struct bpart) * p->nr_bparts_out);
    swift_free("bparts_out", p->bparts_out);
    p->bparts_out = tp;
  }

  /* Copy the parts and xparts data to the buffer. */
  memcpy(&p->bparts_out[p->nr_bparts_out], bparts, sizeof(struct bpart) * N);

  /* Increase the counters. */
  p->nr_bparts_out += N;
}

/**
 * @brief Load sinks onto a proxy for exchange.
 *
 * @param p The #proxy.
 * @param sinks Pointer to an array of #sink to send.
 * @param N The number of sinks.
 */
void proxy_sinks_load(struct proxy *p, const struct sink *sinks, int N) {

  /* Is there enough space in the buffer? */
  if (p->nr_sinks_out + N > p->size_sinks_out) {
    do {
      p->size_sinks_out *= proxy_buffgrow;
    } while (p->nr_sinks_out + N > p->size_sinks_out);
    struct sink *tp;
    if ((tp = (struct sink *)swift_malloc(
             "sinks_out", sizeof(struct sink) * p->size_sinks_out)) == NULL)
      error("Failed to re-allocate sinks_out buffers.");
    memcpy(tp, p->sinks_out, sizeof(struct sink) * p->nr_sinks_out);
    swift_free("sinks_out", p->sinks_out);
    p->sinks_out = tp;
  }

  /* Copy the parts and xparts data to the buffer. */
  memcpy(&p->sinks_out[p->nr_sinks_out], sinks, sizeof(struct sink) * N);

  /* Increase the counters. */
  p->nr_sinks_out += N;
}

/**
 * @brief Frees the memory allocated for the particle proxies and sets their
 * size back to the initial state.
 *
 * @param p The #proxy.
 */
void proxy_free_particle_buffers(struct proxy *p) {

  if (p->size_parts_out > proxy_buffinit) {
    swift_free("parts_out", p->parts_out);
    swift_free("xparts_out", p->xparts_out);
    p->size_parts_out = proxy_buffinit;
    if ((p->parts_out = (struct part *)swift_malloc(
             "parts_out", sizeof(struct part) * p->size_parts_out)) == NULL)
      error("Failed to allocate parts_out buffers.");
    if ((p->xparts_out = (struct xpart *)swift_malloc(
             "xparts_out", sizeof(struct xpart) * p->size_parts_out)) == NULL)
      error("Failed to allocate xparts_out buffers.");
  }
  if (p->size_parts_in > proxy_buffinit) {
    swift_free("parts_in", p->parts_in);
    swift_free("xparts_in", p->xparts_in);
    p->size_parts_in = proxy_buffinit;
    if ((p->parts_in = (struct part *)swift_malloc(
             "parts_in", sizeof(struct part) * p->size_parts_in)) == NULL)
      error("Failed to allocate parts_in buffers.");
    if ((p->xparts_in = (struct xpart *)swift_malloc(
             "xparts_in", sizeof(struct xpart) * p->size_parts_in)) == NULL)
      error("Failed to allocate xparts_in buffers.");
  }

  if (p->size_gparts_out > proxy_buffinit) {
    swift_free("gparts_out", p->gparts_out);
    p->size_gparts_out = proxy_buffinit;
    if ((p->gparts_out = (struct gpart *)swift_malloc(
             "gparts_out", sizeof(struct gpart) * p->size_gparts_out)) == NULL)
      error("Failed to allocate gparts_out buffers.");
  }
  if (p->size_gparts_in > proxy_buffinit) {
    swift_free("gparts_in", p->gparts_in);
    p->size_gparts_in = proxy_buffinit;
    if ((p->gparts_in = (struct gpart *)swift_malloc(
             "gparts_in", sizeof(struct gpart) * p->size_gparts_in)) == NULL)
      error("Failed to allocate gparts_in buffers.");
  }

  if (p->size_sparts_out > proxy_buffinit) {
    swift_free("sparts_out", p->sparts_out);
    p->size_sparts_out = proxy_buffinit;
    if ((p->sparts_out = (struct spart *)swift_malloc(
             "sparts_out", sizeof(struct spart) * p->size_sparts_out)) == NULL)
      error("Failed to allocate sparts_out buffers.");
  }
  if (p->size_sparts_in > proxy_buffinit) {
    swift_free("sparts_in", p->sparts_in);
    p->size_sparts_in = proxy_buffinit;
    if ((p->sparts_in = (struct spart *)swift_malloc(
             "sparts_in", sizeof(struct spart) * p->size_sparts_in)) == NULL)
      error("Failed to allocate sparts_in buffers.");
  }

  if (p->size_bparts_out > proxy_buffinit) {
    swift_free("bparts_out", p->bparts_out);
    p->size_bparts_out = proxy_buffinit;
    if ((p->bparts_out = (struct bpart *)swift_malloc(
             "bparts_out", sizeof(struct bpart) * p->size_bparts_out)) == NULL)
      error("Failed to allocate bparts_out buffers.");
  }
  if (p->size_bparts_in > proxy_buffinit) {
    swift_free("bparts_in", p->bparts_in);
    p->size_bparts_in = proxy_buffinit;
    if ((p->bparts_in = (struct bpart *)swift_malloc(
             "bparts_in", sizeof(struct bpart) * p->size_bparts_in)) == NULL)
      error("Failed to allocate bparts_in buffers.");
  }

  if (p->size_sinks_out > proxy_buffinit) {
    swift_free("sinks_out", p->sinks_out);
    p->size_sinks_out = proxy_buffinit;
    if ((p->sinks_out = (struct sink *)swift_malloc(
             "sinks_out", sizeof(struct sink) * p->size_sinks_out)) == NULL)
      error("Failed to allocate sinks_out buffers.");
  }
  if (p->size_sinks_in > proxy_buffinit) {
    swift_free("sinks_in", p->sinks_in);
    p->size_sinks_in = proxy_buffinit;
    if ((p->sinks_in = (struct sink *)swift_malloc(
             "sinks_in", sizeof(struct sink) * p->size_sinks_in)) == NULL)
      error("Failed to allocate sinks_in buffers.");
  }
}

/**
 * @brief Initialize the given proxy.
 *
 * @param p The #proxy.
 * @param mynodeID The node this proxy is running on.
 * @param nodeID The node with which this proxy will communicate.
 */
void proxy_init(struct proxy *p, int mynodeID, int nodeID) {

  /* Set the nodeID. */
  p->mynodeID = mynodeID;
  p->nodeID = nodeID;

  /* Allocate the cell send and receive buffers, if needed. */
  if (p->cells_in == NULL) {
    p->size_cells_in = proxy_buffinit;
    if ((p->cells_in = (struct cell **)swift_malloc(
             "cells_in", sizeof(void *) * p->size_cells_in)) == NULL)
      error("Failed to allocate cells_in buffer.");
    if ((p->cells_in_type = (int *)swift_malloc(
             "cells_in_type", sizeof(int) * p->size_cells_in)) == NULL)
      error("Failed to allocate cells_in_type buffer.");
  }
  p->nr_cells_in = 0;
  if (p->cells_out == NULL) {
    p->size_cells_out = proxy_buffinit;
    if ((p->cells_out = (struct cell **)swift_malloc(
             "cells_out", sizeof(void *) * p->size_cells_out)) == NULL)
      error("Failed to allocate cells_out buffer.");
    if ((p->cells_out_type = (int *)swift_malloc(
             "cells_out_type", sizeof(int) * p->size_cells_out)) == NULL)
      error("Failed to allocate cells_out_type buffer.");
  }
  p->nr_cells_out = 0;

  /* Allocate the part send and receive buffers, if needed. */
  if (p->parts_in == NULL) {
    p->size_parts_in = proxy_buffinit;
    if ((p->parts_in = (struct part *)swift_malloc(
             "parts_in", sizeof(struct part) * p->size_parts_in)) == NULL ||
        (p->xparts_in = (struct xpart *)swift_malloc(
             "xparts_in", sizeof(struct xpart) * p->size_parts_in)) == NULL)
      error("Failed to allocate parts_in buffers.");
  }
  p->nr_parts_in = 0;
  if (p->parts_out == NULL) {
    p->size_parts_out = proxy_buffinit;
    if ((p->parts_out = (struct part *)swift_malloc(
             "parts_out", sizeof(struct part) * p->size_parts_out)) == NULL ||
        (p->xparts_out = (struct xpart *)swift_malloc(
             "xparts_out", sizeof(struct xpart) * p->size_parts_out)) == NULL)
      error("Failed to allocate parts_out buffers.");
  }
  p->nr_parts_out = 0;

  /* Allocate the gpart send and receive buffers, if needed. */
  if (p->gparts_in == NULL) {
    p->size_gparts_in = proxy_buffinit;
    if ((p->gparts_in = (struct gpart *)swift_malloc(
             "gparts_in", sizeof(struct gpart) * p->size_gparts_in)) == NULL)
      error("Failed to allocate gparts_in buffers.");
  }
  p->nr_gparts_in = 0;
  if (p->gparts_out == NULL) {
    p->size_gparts_out = proxy_buffinit;
    if ((p->gparts_out = (struct gpart *)swift_malloc(
             "gparts_out", sizeof(struct gpart) * p->size_gparts_out)) == NULL)
      error("Failed to allocate gparts_out buffers.");
  }
  p->nr_gparts_out = 0;

  /* Allocate the spart send and receive buffers, if needed. */
  if (p->sparts_in == NULL) {
    p->size_sparts_in = proxy_buffinit;
    if ((p->sparts_in = (struct spart *)swift_malloc(
             "sparts_in", sizeof(struct spart) * p->size_sparts_in)) == NULL)
      error("Failed to allocate sparts_in buffers.");
  }
  p->nr_sparts_in = 0;
  if (p->sparts_out == NULL) {
    p->size_sparts_out = proxy_buffinit;
    if ((p->sparts_out = (struct spart *)swift_malloc(
             "sparts_out", sizeof(struct spart) * p->size_sparts_out)) == NULL)
      error("Failed to allocate sparts_out buffers.");
  }
  p->nr_sparts_out = 0;

  /* Allocate the bpart send and receive buffers, if needed. */
  if (p->bparts_in == NULL) {
    p->size_bparts_in = proxy_buffinit;
    if ((p->bparts_in = (struct bpart *)swift_malloc(
             "bparts_in", sizeof(struct bpart) * p->size_bparts_in)) == NULL)
      error("Failed to allocate bparts_in buffers.");
  }
  p->nr_bparts_in = 0;
  if (p->bparts_out == NULL) {
    p->size_bparts_out = proxy_buffinit;
    if ((p->bparts_out = (struct bpart *)swift_malloc(
             "bparts_out", sizeof(struct bpart) * p->size_bparts_out)) == NULL)
      error("Failed to allocate bparts_out buffers.");
  }
  p->nr_bparts_out = 0;

  /* Allocate the sinks send and receive buffers, if needed. */
  if (p->sinks_in == NULL) {
    p->size_sinks_in = proxy_buffinit;
    if ((p->sinks_in = (struct sink *)swift_malloc(
             "sinks_in", sizeof(struct sink) * p->size_sinks_in)) == NULL)
      error("Failed to allocate sinks_in buffers.");
  }
  p->nr_sinks_in = 0;
  if (p->sinks_out == NULL) {
    p->size_sinks_out = proxy_buffinit;
    if ((p->sinks_out = (struct sink *)swift_malloc(
             "sinks_out", sizeof(struct sink) * p->size_sinks_out)) == NULL)
      error("Failed to allocate sinks_out buffers.");
  }
  p->nr_sinks_out = 0;
}

/**
 * @brief Free the memory allocated by a #proxy
 */
void proxy_clean(struct proxy *p) {

  swift_free("cells_in", p->cells_in);
  swift_free("cells_out", p->cells_out);
  swift_free("cells_in_type", p->cells_in_type);
  swift_free("cells_out_type", p->cells_out_type);
  swift_free("pcells_in", p->pcells_in);
  swift_free("pcells_out", p->pcells_out);
  swift_free("parts_out", p->parts_out);
  swift_free("xparts_out", p->xparts_out);
  swift_free("gparts_out", p->gparts_out);
  swift_free("sparts_out", p->sparts_out);
  swift_free("bparts_out", p->bparts_out);
  swift_free("sinks_out", p->sinks_out);
  swift_free("parts_in", p->parts_in);
  swift_free("xparts_in", p->xparts_in);
  swift_free("gparts_in", p->gparts_in);
  swift_free("sparts_in", p->sparts_in);
  swift_free("bparts_in", p->bparts_in);
  swift_free("sinks_in", p->sinks_in);
}
