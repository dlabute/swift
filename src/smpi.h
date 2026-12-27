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

#ifndef SMPI_H
#define SMPI_H

#include <mpi.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>

/* SMPI reports failures to stderr and aborts the MPI job. If MPI cannot
 * start, the process exits with a failure status. */

/* Opaque handle for a private communicator, valid until shutdown. */
typedef const struct SMPIMessageContextImpl *SMPIMessageContext;

/* Identify the sender or receiver and the message to transfer.
 *
 * peer_rank is the destination when sending and the source when receiving.
 * message_tag is a non-negative application-assigned tag within the range
 * supported by the message context.
 * A NULL message_context selects the world communicator for smpi_send()
 * and smpi_recv(). Separate contexts can reuse the same peer and tag
 * independently.
 */
typedef struct {
  int peer_rank;
  int message_tag;
  SMPIMessageContext message_context;
} SMPIEnvelope;

/* Handle a completed send or receive on the SMPI progress thread.
 *
 * For sends, length is the submitted size. For receives, length is the
 * number of bytes received. The application owns the buffer. cb_data is
 * the pointer passed to smpi_send() or smpi_recv().
 */
typedef void (*SMPITransferCB)(void *data, size_t length, void *cb_data);

/* Initialize MPI on the calling thread, then start the SMPI progress thread.
 *
 * Call once per process. SMPI reads SMPI_SEND_WINDOW and SMPI_RECV_WINDOW
 * from the environment before starting the thread. They limit outstanding
 * sends and receives respectively. Unset variables use the defaults.
 * Specify positive decimal integers. Both windows and the wake-up request
 * together must fit in the int count accepted by MPI_Waitsome().
 *
 * The cached rank, size and MPI version are available when this function
 * returns. Call smpi_shutdown() on the same thread that called smpi_init().
 *
 * This function creates no private message context. Use NULL for ordinary
 * sends and receives on the world communicator.
 */
void smpi_init(void);

/* Return this process's zero-based rank in the job.
 * Call only after SMPI initialization has completed successfully. */
int smpi_get_rank(void);

/* Return the total number of ranks in the job.
 * Call only after SMPI initialization has completed successfully. */
int smpi_get_size(void);

/* Return the native world communicator for external library calls.
 * Use this borrowed handle after smpi_init() and before smpi_shutdown().
 * Do not modify or free the communicator. */
MPI_Comm smpi_get_comm_world(void);

/* Check the result of a native MPI call made for an external library.
 * On failure, report the operation and MPI error, then abort the job.
 * Call while MPI is active and supply a non-NULL operation name. */
void smpi_check_result(int result, const char *operation);

/* Return the major MPI standard version supported by the runtime.
 * Call only after SMPI initialization has completed successfully. */
int smpi_get_version_major(void);

/* Return the minor MPI standard version supported by the runtime.
 * Call only after SMPI initialization has completed successfully. */
int smpi_get_version_minor(void);

/* Return the MPI library version string owned by SMPI.
 * Call only after SMPI initialization has completed successfully.
 * Do not modify or free the returned string. */
const char *smpi_get_library_version(void);

/* Block the caller until every rank in the job has entered the barrier.
 *
 * Call after smpi_init(). All ranks must call barriers in the same order.
 * The calling thread executes MPI_Barrier() directly.
 */
void smpi_barrier(void);

/* Broadcast bytes from the root rank's buffer to every other rank in the job.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and supply the same root and byte count. On the root, data holds the bytes
 * to send. On other ranks, data must have room for the message. A zero-byte
 * broadcast still participates in the collective and allows NULL data.
 * A single broadcast can transfer at most INT_MAX bytes.
 *
 * The calling thread executes MPI_Bcast() directly.
 * The caller blocks until its local buffer is ready to use.
 */
void smpi_bcast(void *data, size_t bytes, int root);

/* Gather one fixed-size block from each rank into rank order on root.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and agree on root and bytes_per_rank. Each rank supplies bytes_per_rank
 * bytes in send_data. On root, recv_data must hold one block per rank and
 * must not overlap send_data. Other ranks may pass NULL for recv_data.
 * Each block is limited to INT_MAX bytes. Zero bytes still participate
 * and allow NULL buffers.
 *
 * The calling thread executes the collective directly and blocks until
 * its local buffers can be reused.
 */
void smpi_gather(const void *send_data, void *recv_data, size_t bytes_per_rank,
                 int root);

/* Gather one fixed-size block from each rank into rank order on every rank.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and agree on bytes_per_rank. Each rank supplies bytes_per_rank bytes in
 * send_data. On every rank, recv_data must hold one block per rank and must
 * not overlap send_data. Each block is limited to INT_MAX bytes. Zero bytes
 * still participate and allow NULL buffers.
 *
 * The calling thread executes the collective directly and blocks until
 * the local result is available.
 */
void smpi_allgather(const void *send_data, void *recv_data,
                    size_t bytes_per_rank);

/* Exchange one fixed-size block between every pair of ranks, including self.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and agree on bytes_per_rank. Each buffer holds one block of bytes_per_rank
 * bytes per rank. Arrange send_data in destination rank order. recv_data
 * receives blocks in source rank order. The buffers must not overlap.
 * Each block is limited to INT_MAX bytes. Zero bytes still participate
 * and allow NULL buffers.
 *
 * The calling thread executes the collective directly and blocks until
 * the local result is available.
 */
void smpi_alltoall(const void *send_data, void *recv_data,
                   size_t bytes_per_rank);

/* Gather variable numbers of elements from all ranks onto root.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and agree on root, element_size (1 to INT_MAX bytes) and counts.
 * Rank i sends counts[i] elements. On root, offsets[i] gives the first element
 * in recv_data for rank i. Other ranks may pass NULL for recv_data and
 * offsets. Counts and offsets are nonnegative ints, one per rank.
 *
 * On root, pass identical buffers if its contribution is already at
 * offsets[root] in recv_data. Otherwise use separate buffers. Receive
 * regions must not overlap. A rank with no data still participates.
 * The calling thread blocks until its local buffers can be reused.
 */
void smpi_gatherv(const void *send_data, void *recv_data, const int *counts,
                  const int *offsets, size_t element_size, int root);

/* Gather variable numbers of elements from all ranks onto every rank.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and agree on element_size (1 to INT_MAX bytes) and counts.
 * Rank i sends counts[i] elements to each rank. Each places them at element
 * offsets[i] in recv_data. Counts and offsets are nonnegative ints, one
 * per rank. Receive regions must not overlap.
 *
 * Pass identical buffers if the local contribution is already at its
 * offset in recv_data. Otherwise use separate buffers. A rank with no
 * data still participates. The calling thread blocks until the local
 * result is available.
 */
void smpi_allgatherv(const void *send_data, void *recv_data, const int *counts,
                     const int *offsets, size_t element_size);

/* Exchange variable numbers of elements between all pairs of ranks.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and agree on element_size (1 to INT_MAX bytes).
 * Send send_counts[i] elements at send_offsets[i] to rank i.
 * Receive recv_counts[i] elements from rank i at recv_offsets[i].
 * Offsets are measured in elements. Each pair must agree on the
 * count. Counts and offsets are nonnegative ints, one per rank.
 *
 * Use separate buffers and nonoverlapping receive regions. A rank with
 * no data still participates. The calling thread blocks until its local
 * buffers can be reused.
 */
void smpi_alltoallv(const void *send_data, const int *send_counts,
                     const int *send_offsets, void *recv_data,
                     const int *recv_counts, const int *recv_offsets,
                     size_t element_size);

/* C element type of a reduction buffer. */
typedef enum {
  SMPI_CHAR = 0,
  SMPI_SIGNED_CHAR,
  SMPI_INT,
  SMPI_LONG_LONG,
  SMPI_FLOAT,
  SMPI_DOUBLE
} SMPIDataType;

/* Bitwise OR (SMPI_BOR) requires an integer element type. */
typedef enum { SMPI_SUM = 0, SMPI_MIN, SMPI_MAX, SMPI_BOR } SMPIReductionOp;

/* Reduce count elements across all ranks and return the result to every rank.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and specify the same element count, type and operation. The operation is
 * applied element by element. Pass identical buffers to reduce in place.
 * Otherwise the buffers must not overlap. A zero count still participates
 * and allows NULL buffers. The count must not exceed INT_MAX.
 *
 * The calling thread executes the collective directly and blocks until
 * the local result is available.
 */
void smpi_allreduce(const void *send_data, void *recv_data, size_t count,
                    SMPIDataType type, SMPIReductionOp op);

/* Reduce count elements across all ranks and return the result to root.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and specify the same element count, type, operation and root. The operation
 * is applied element by element. On root, pass identical buffers to reduce
 * in place or separate buffers that do not overlap. Other ranks ignore
 * recv_data and may pass NULL for it. A zero count still participates
 * and allows NULL buffers. The count must not exceed INT_MAX.
 *
 * The calling thread executes the collective directly and blocks until
 * its local buffers can be reused.
 */
void smpi_reduce(const void *send_data, void *recv_data, size_t count,
                 SMPIDataType type, SMPIReductionOp op, int root);

/* Combine count input elements with the corresponding elements in inout.
 *
 * Update inout without modifying input. The operation must be associative
 * and commutative. SMPI may invoke the callback repeatedly on subarrays.
 * The callback must not perform communication or depend on the caller's
 * thread or on the order in which elements are presented.
 */
typedef void (*SMPIReduceCB)(const void *input, void *inout, size_t count);

/* Reduce count elements using reduce_cb and return the result to every rank.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and agree on count, element_size in bytes and the reduction operation.
 * Supply a non-NULL callback. Pass identical buffers to reduce in place or
 * separate buffers that do not overlap. A zero count still participates and
 * allows NULL buffers. The count and element size must fit in an int, and
 * element_size must be positive.
 *
 * The calling thread executes the collective directly and blocks until
 * the local result is available.
 */
void smpi_allreduce_custom(const void *send_data, void *recv_data,
                           size_t count, size_t element_size,
                           SMPIReduceCB reduce_cb);

/* Reduce count elements using reduce_cb and return the result to root.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and agree on count, element_size in bytes, root and the reduction operation.
 * Supply a non-NULL callback. On root, pass identical buffers to reduce in
 * place or separate buffers that do not overlap. Other ranks may pass NULL
 * for recv_data. A zero count still participates and allows NULL buffers.
 * The count and element size must fit in an int, and element_size must be
 * positive.
 *
 * The calling thread executes the collective directly and blocks until
 * its local buffers can be reused.
 */
void smpi_reduce_custom(const void *send_data, void *recv_data, size_t count,
                        size_t element_size, SMPIReduceCB reduce_cb, int root);

/* Sum count elements over ranks lower than the calling rank.
 *
 * Call after smpi_init(). All ranks must issue collectives in the same order
 * and specify the same element count. Each recv_data element receives the
 * sum of the corresponding send_data elements on lower ranks. Rank zero
 * receives zeros. Each sum must fit in size_t.
 *
 * Pass identical buffers to sum in place or separate buffers that do not
 * overlap. A zero count still participates and allows NULL buffers.
 * The count must not exceed INT_MAX.
 *
 * The calling thread executes the collective directly and blocks until
 * the local result is available.
 */
void smpi_exscan_sum(const size_t *send_data, size_t *recv_data, size_t count);

/* Create a private MPI communicator.
 *
 * Call after smpi_init(). All ranks must create contexts in the same order.
 * The calling thread duplicates MPI_COMM_WORLD with MPI_Comm_dup().
 * Returns a local handle valid until smpi_shutdown().
 */
SMPIMessageContext smpi_create_message_context(void);

/* Send an MPI message to the rank specified by envelope.peer_rank.
 *
 * Send length bytes from data with the tag envelope.message_tag.
 * Set message_context to NULL to use the world communicator or pass a
 * handle from smpi_create_message_context() to use a private communicator.
 * The destination receives the message with smpi_recv() or smpi_recv_wait().
 *
 * This call is asynchronous and requires a non-NULL callback. It returns
 * after submission. The progress thread calls transfer_cb(data, length,
 * cb_data) when the send completes. Keep data valid and unchanged until
 * then. Keep cb_data valid until the callback returns.
 *
 * SMPI issues sends in submission order. Each send holds one window
 * slot until it completes. Receives may bypass queued sends. Sends may
 * complete out of order.
 */
void smpi_send(SMPIEnvelope envelope, void *data, size_t length,
               SMPITransferCB transfer_cb, void *cb_data);

/* Send an ordinary message and wait for its completion.
 * The envelope, tag, and message matching rules are the same as smpi_send().
 * The caller can reuse data after this function returns. No callback is used.
 * Do not call from the SMPI progress thread. */
void smpi_send_wait(SMPIEnvelope envelope, void *data, size_t length);

/* Receive an MPI message from envelope.peer_rank into the caller's buffer.
 *
 * The buffer data must have room for length bytes. The sender must use
 * smpi_send() or smpi_send_wait() with the same tag and message context.
 * Set message_context to NULL to use the world communicator or pass a
 * handle from smpi_create_message_context() to use a private communicator.
 *
 * This call is asynchronous and requires a non-NULL callback. It returns
 * after submission. When the receive completes, the progress thread calls
 * transfer_cb(data, bytes_received, cb_data). Keep cb_data valid
 * until the callback returns. Do not access data until the receive completes.
 *
 * SMPI posts explicit receives in submission order, even when the send
 * window is full. Receives may complete out of order.
 */
void smpi_recv(SMPIEnvelope envelope, void *data, size_t length,
               SMPITransferCB transfer_cb, void *cb_data);

/* Receive an ordinary message and wait for its completion.
 * The envelope, matching rules, and buffer capacity are as for smpi_recv().
 * The caller can access data after this function returns. No callback is used.
 * The actual received byte count is not returned by this interface.
 * Do not call from the SMPI progress thread. */
void smpi_recv_wait(SMPIEnvelope envelope, void *data, size_t length);

/* Track a group of transfers. Declare SMPIBatch batch = SMPI_BATCH_INITIALIZER
 * and pass its address to SMPI. Only SMPI accesses the fields. Do not copy
 * an initialized batch. Wait for completion before reusing it. */
typedef struct {
  pthread_mutex_t mutex;
  pthread_cond_t done;
  size_t pending;
} SMPIBatch;

#define SMPI_BATCH_INITIALIZER         \
  {.mutex = PTHREAD_MUTEX_INITIALIZER, \
   .done = PTHREAD_COND_INITIALIZER,   \
   .pending = 0}

/* Submit a send of length bytes to envelope.peer_rank without waiting.
 * The destination posts a matching receive with the same context and tag.
 * Keep data valid and unchanged until smpi_batch_wait() returns. Multiple
 * threads may submit to the same batch. */
void smpi_batch_send(SMPIBatch *batch, SMPIEnvelope envelope, void *data,
                     size_t length);

/* Submit a receive of up to length bytes from envelope.peer_rank without
 * waiting. Match an ordinary send with the same context and tag. Keep data
 * valid and do not access it until smpi_batch_wait() returns. Multiple
 * threads may submit to the same batch. */
void smpi_batch_recv(SMPIBatch *batch, SMPIEnvelope envelope, void *data,
                     size_t length);

/* Wait for every accepted transfer in this batch.
 *
 * Finish submitting transfers before waiting. Only one thread may wait on
 * a batch. Never wait on the progress thread. An empty batch returns
 * immediately. The batch must be non-NULL and can be reused after the
 * wait returns.
 */
void smpi_batch_wait(SMPIBatch *batch);

/* Abort the entire MPI job after a fatal error.
 * Call while MPI is active, after printing any diagnostics. This function
 * does not wait for outstanding transfers and never returns. */
void smpi_abort(void);

/* Stop and join the progress thread, then finalize MPI.
 *
 * Call once on the thread that called smpi_init(). Before calling, stop
 * submitting new work and wait for all outstanding transfers to complete.
 */
void smpi_shutdown(void);

#endif /* SMPI_H */
