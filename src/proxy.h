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
#ifndef SWIFT_PROXY_H
#define SWIFT_PROXY_H

/* Includes. */
#include "cell.h"
#include "part.h"
#include "space.h"

#ifdef WITH_MPI
#include <pthread.h>
#include "smpi.h"

/* The engine consumes completed counts and particle buffers independently. */
struct proxy_parts_exchange {
  pthread_mutex_t lock;
  pthread_cond_t ready;
  struct proxy *counts, *particles;
  SMPIBatch sends;
  int remaining;
};
#endif

/* Some constants. */
#define proxy_buffgrow 1.5
#define proxy_buffinit 100

/* Gas and extended gas particles share a count. */
#define PROXY_EXCHANGE_NUMBER_PARTICLE_TYPES 5

/* Proxy tag arithmetic. */
#define proxy_tag_shift 9
#define proxy_tag_count 0
#define proxy_tag_parts 1
#define proxy_tag_xparts 2
#define proxy_tag_gparts 3
#define proxy_tag_sparts 4
#define proxy_tag_bparts 5
#define proxy_tag_sinks 6
#define proxy_tag_cells 7

/**
 * @brief The different reasons a cell can be in a proxy
 */
enum proxy_cell_type {
  proxy_cell_type_none = 0,
  proxy_cell_type_hydro = (1 << 0),
  proxy_cell_type_gravity = (1 << 1),
};

/* Data structure for the proxy. */
struct proxy {

  /* ID of the node this proxy represents. */
  int mynodeID, nodeID;

  /* Incoming cells. */
  struct cell **cells_in;
  int *cells_in_type;
  struct pcell *pcells_in;
  int nr_cells_in, size_cells_in, size_pcells_in;

  /* Outgoing cells. */
  struct cell **cells_out;
  int *cells_out_type;
  struct pcell *pcells_out;
  int nr_cells_out, size_cells_out, size_pcells_out;

  /* The parts and xparts buffers for input and output. */
  struct part *parts_in, *parts_out;
  struct xpart *xparts_in, *xparts_out;
  struct gpart *gparts_in, *gparts_out;
  struct spart *sparts_in, *sparts_out;
  struct bpart *bparts_in, *bparts_out;
  struct sink *sinks_in, *sinks_out;
  int size_parts_in, size_parts_out;
  int nr_parts_in, nr_parts_out;
  int size_gparts_in, size_gparts_out;
  int nr_gparts_in, nr_gparts_out;
  int size_sparts_in, size_sparts_out;
  int nr_sparts_in, nr_sparts_out;
  int size_bparts_in, size_bparts_out;
  int nr_bparts_in, nr_bparts_out;
  int size_sinks_in, size_sinks_out;
  int nr_sinks_in, nr_sinks_out;

  /* Buffer to hold the incomming/outgoing particle counts. */
  int buff_out[PROXY_EXCHANGE_NUMBER_PARTICLE_TYPES],
      buff_in[PROXY_EXCHANGE_NUMBER_PARTICLE_TYPES];

#ifdef WITH_MPI
  /* One proxy can be ready for counts or particles, never both. */
  struct proxy_parts_exchange *exchange;
  struct proxy *next_ready;
  int pending_receives;
#endif
};

/* Function prototypes. */
void proxy_init(struct proxy *p, int mynodeID, int nodeID);
void proxy_clean(struct proxy *p);
void proxy_parts_load(struct proxy *p, const struct part *parts,
                      const struct xpart *xparts, int N);
void proxy_gparts_load(struct proxy *p, const struct gpart *gparts, int N);
void proxy_sparts_load(struct proxy *p, const struct spart *sparts, int N);
void proxy_bparts_load(struct proxy *p, const struct bpart *bparts, int N);
void proxy_sinks_load(struct proxy *p, const struct sink *sinks, int N);
void proxy_free_particle_buffers(struct proxy *p);
#ifdef WITH_MPI
void proxy_parts_exchange_start(struct proxy_parts_exchange *exchange,
                                struct proxy *proxies, int num_proxies);
struct proxy *proxy_parts_exchange_next(struct proxy_parts_exchange *exchange);
void proxy_parts_exchange_finish(struct proxy_parts_exchange *exchange);
#endif
void proxy_addcell_in(struct proxy *p, struct cell *c, int type);
void proxy_addcell_out(struct proxy *p, struct cell *c, int type);
void proxy_cells_exchange(struct proxy *proxies, int num_proxies,
                          struct space *s, int with_gravity);
void proxy_tags_exchange(struct proxy *proxies, int num_proxies,
                         struct space *s);
void proxy_grid_extra_exchange(struct proxy *proxies, int num_proxies,
                               struct space *s);

#endif /* SWIFT_PROXY_H */
