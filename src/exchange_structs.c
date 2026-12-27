/*******************************************************************************
 * This file is part of SWIFT.
 * Copyright (c) 2021 John Helly (j.c.helly@durham.ac.uk)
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

/* Standard headers. */
#include <stddef.h>
#include <stdint.h>

/* MPI headers. */
#ifdef WITH_MPI
#include "smpi.h"
#endif

/* Local headers. */
#include "error.h"
#include "exchange_structs.h"

/**
 * @brief Exchange arrays of structs with all ranks, including this rank.
 *
 * The caller provides both buffers, with elements grouped in rank order.
 * All transfers complete before this function returns.
 *
 * @param nr_send Number of elements to send to each rank.
 * @param sendbuf Source buffer.
 * @param nr_recv Number of elements to receive from each rank.
 * @param recvbuf Destination buffer.
 * @param element_size Size of one element in bytes.
 */
void exchange_structs(size_t *nr_send, void *sendbuf, size_t *nr_recv,
                      void *recvbuf, size_t element_size) {

#ifdef WITH_MPI
  const int nodeID = smpi_get_rank();
  const int nr_nodes = smpi_get_size();
  if (element_size == 0) return;

  /* Validate both buffer sizes in elements before submitting transfers. */
  size_t send_left = SIZE_MAX / element_size;
  size_t recv_left = SIZE_MAX / element_size;
  for (int i = 0; i < nr_nodes; ++i) {
    if (nr_send[i] > send_left || nr_recv[i] > recv_left)
      error("Struct exchange buffer size overflow on rank %d.", nodeID);
    send_left -= nr_send[i];
    recv_left -= nr_recv[i];
  }

  SMPIBatch batch = SMPI_BATCH_INITIALIZER;
  SMPIEnvelope envelope = {.message_tag = 0, .message_context = NULL};

  /* Post all sends, including any transfer to this rank. */
  size_t send_offset = 0;
  for (int i = 0; i < nr_nodes; ++i) {
    if (nr_send[i] == 0) continue;

    envelope.peer_rank = i;
    const size_t bytes = nr_send[i] * element_size;
    smpi_batch_send(&batch, envelope, (char *)sendbuf + send_offset, bytes);
    send_offset += bytes;
  }

  /* Post all receives before waiting for any transfer. */
  size_t recv_offset = 0;
  for (int i = 0; i < nr_nodes; ++i) {
    if (nr_recv[i] == 0) continue;

    envelope.peer_rank = i;
    const size_t bytes = nr_recv[i] * element_size;
    smpi_batch_recv(&batch, envelope, (char *)recvbuf + recv_offset, bytes);
    recv_offset += bytes;
  }

  smpi_batch_wait(&batch);
#else
  error("should only be called in MPI mode");
#endif
}
