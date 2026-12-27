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

/* Config parameters. */
#include <config.h>

/* Standard headers. */
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* MPI headers. */
#include "smpi.h"

/* -------------------------------------------------------------------------- *
 * Initialization and shutdown. */
static int global_send_window, global_recv_window;
static pthread_t global_thread;
static int global_rank = -1, global_size, global_tag_ub;
static int global_vmajor, global_vminor;
static char global_library_version[MPI_MAX_LIBRARY_VERSION_STRING];
static bool shutdown_requested = false;

static void *progress_worker_thread_cb(void *arg);

/* Request types used by point-to-point messages and their progress thread. */
enum P2PRequestType {
  REQ_WAKE_UP, /* Internal wake-up request for main message thread. */
  REQ_SEND,     /* Point-to-point async payload send (MPI_Isend). */
  REQ_RECV_DATA /* Receive a payload using MPI_Irecv() */
};

/* A P2POp represents one message requested by the application. */
typedef struct P2POp {
  struct P2POp *next;
  enum P2PRequestType type;
  SMPIEnvelope envelope;
  void *data;
  size_t length;
  SMPITransferCB transfer_cb;
  void *cb_data;
} P2POp;

/* Terminate the job even when the progress thread is blocked. */
void smpi_abort(void) {
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  _Exit(EXIT_FAILURE);
}

static void fatal_error(int line, const P2POp *op, int mpi_error_code,
                        const char *format, ...)
{
  fprintf(stderr, "SMPI fatal error on rank %d at %s:%d: ",
          global_rank, __FILE__, line);

  va_list args;
  va_start(args, format);
  vfprintf(stderr, format, args);
  va_end(args);

  if (op)
    fprintf(stderr, " (peer %d, tag %d, bytes %zu)",
            op->envelope.peer_rank, op->envelope.message_tag, op->length);

  if (mpi_error_code != MPI_SUCCESS) {
    char message[MPI_MAX_ERROR_STRING];
    int length;
    if (MPI_Error_string(mpi_error_code, message, &length) == MPI_SUCCESS)
      fprintf(stderr, " MPI error %d: %.*s", mpi_error_code, length, message);
  }

  fprintf(stderr, "\n");
  fflush(stderr);
  smpi_abort();
}

#define FATAL_OP(op, rc, ...) fatal_error(__LINE__, op, rc, __VA_ARGS__)
#define FATAL(...) FATAL_OP(NULL, MPI_SUCCESS, __VA_ARGS__)

/* Check native MPI calls made by external library integrations. */
void smpi_check_result(int result, const char *operation) {
  if (result != MPI_SUCCESS) FATAL_OP(NULL, result, "%s failed.", operation);
}

#define MPI_CHECK_OP(op, expr)                                    \
  do {                                                            \
    const int r = (expr);                                         \
    if (r != MPI_SUCCESS) FATAL_OP(op, r, "%s failed.", #expr);   \
  } while (0)
#define MPI_CHECK(expr) MPI_CHECK_OP(NULL, expr)

#define MPI_CHECK_MSG(expr, ...)                                             \
  do {                                                                       \
    const int mpi_result = (expr);                                           \
    if (mpi_result != MPI_SUCCESS) FATAL_OP(NULL, mpi_result, __VA_ARGS__);  \
  } while (0)

#define MUTEX_LOCK(mutex)                                           \
  do {                                                              \
    const int e = pthread_mutex_lock(mutex);                        \
    if (e != 0) FATAL("Mutex lock(%s) failed: %s", #mutex, strerror(e)); \
  } while (0)

#define MUTEX_UNLOCK(mutex)                                         \
  do {                                                              \
    const int e = pthread_mutex_unlock(mutex);                      \
    if (e != 0) FATAL("Mutex unlock(%s) failed: %s", #mutex, strerror(e)); \
  } while (0)

#define REALLOC_PTR(ptr, count)                                     \
  do {                                                              \
    const size_t n = (count) * sizeof(**(ptr));                      \
    void *buff = realloc(*(ptr), n);                                \
    if (buff == NULL) FATAL("Cannot allocate %zu bytes.", n);        \
    *(ptr) = buff;                                                  \
  } while (0)

int smpi_get_rank(void) { return global_rank; }
int smpi_get_size(void) { return global_size; }
MPI_Comm smpi_get_comm_world(void) { return MPI_COMM_WORLD; }
int smpi_get_version_major(void) { return global_vmajor; }
int smpi_get_version_minor(void) { return global_vminor; }
const char *smpi_get_library_version(void) { return global_library_version; }

/* MPI initialization runs on the calling thread. */
void smpi_init(void) {
  int thread_level;
  const int rc =
      MPI_Init_thread(NULL, NULL, MPI_THREAD_MULTIPLE, &thread_level);
  if (rc != MPI_SUCCESS) {
    /* There is no valid MPI world to abort if initialization failed. */
    fprintf(stderr, "SMPI fatal error: MPI_Init_thread failed (code %d).\n",
            rc);
    fflush(stderr);
    _Exit(EXIT_FAILURE);
  }

  MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
  MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_SELF, MPI_ERRORS_RETURN));
  MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &global_rank));
  MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &global_size));
  if (thread_level != MPI_THREAD_MULTIPLE)
    FATAL("MPI_Init_thread provided thread level %d, required "
          "MPI_THREAD_MULTIPLE (%d).", thread_level, MPI_THREAD_MULTIPLE);

  int *tag_ub = NULL, length, tag_ub_found;
  MPI_CHECK(MPI_Get_version(&global_vmajor, &global_vminor));
  MPI_CHECK(MPI_Get_library_version(global_library_version, &length));
  MPI_CHECK(
      MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &tag_ub, &tag_ub_found));
  if (!tag_ub_found || tag_ub == NULL) FATAL("MPI_TAG_UB is unavailable.");
  global_tag_ub = *tag_ub;

  const char *sendEnv = getenv("SMPI_SEND_WINDOW");
  const char *recvEnv = getenv("SMPI_RECV_WINDOW");
  global_send_window = sendEnv != NULL ? atoi(sendEnv) : global_size; /* 1 per rank */
  global_recv_window = recvEnv != NULL ? atoi(recvEnv) : 32 * 1024;

  const int thread_error =
      pthread_create(&global_thread, NULL, progress_worker_thread_cb, NULL);
  if (thread_error != 0)
    FATAL("pthread_create failed: %s", strerror(thread_error));
}

/* -------------------------------------------------------------------------- *
 * MPI request queue */

/* Keep descriptors at stable addresses while queued or in flight. */
typedef struct P2POpBlock {
  struct P2POpBlock *next;
  P2POp operations[256];
} P2POpBlock;

typedef struct {
  pthread_mutex_t queue_lock;
  atomic_int wakeup_pending_flag;
  P2POp *send_head, *send_tail;
  P2POp *recv_head, *recv_tail;
  P2POp *free_head;
  P2POpBlock *blocks;
} P2PQueue;

static P2PQueue p2p_queue = {.queue_lock = PTHREAD_MUTEX_INITIALIZER};

struct SMPIMessageContextImpl {
  MPI_Comm ordinary;
};

/* Cross-section entry points used by initialization and shared machinery. */
static void send_wakeup(void);

void smpi_shutdown(void) {
  MUTEX_LOCK(&p2p_queue.queue_lock);
  shutdown_requested = true;
  MUTEX_UNLOCK(&p2p_queue.queue_lock);
  send_wakeup();

  const int thread_error = pthread_join(global_thread, NULL);
  if (thread_error != 0)
    FATAL("pthread_join failed: %s", strerror(thread_error));

  while (p2p_queue.blocks) {
    P2POpBlock *block = p2p_queue.blocks;
    p2p_queue.blocks = block->next;
    free(block);
  }
  p2p_queue.free_head = NULL;

  /* MPI diagnostics and MPI_Abort may no longer be available on return. */
  const int rc = MPI_Finalize();
  if (rc != MPI_SUCCESS) {
    fprintf(stderr,
            "SMPI fatal error on rank %d: MPI_Finalize failed (code %d).\n",
            global_rank, rc);
    fflush(stderr);
    _Exit(EXIT_FAILURE);
  }
}

/* -------------------------------------------------------------------------- *
 * Shared request bookkeeping, queues, and submissions */

/* Send at most one wake-up while the progress thread is in MPI_Waitsome(). */
static const int TAG_WAKE = 100;
static void send_wakeup(void) {
  if (atomic_exchange(&p2p_queue.wakeup_pending_flag, 1)) return;

  MPI_Request request; /* Use a detached request pattern to send the wake-up. */
  MPI_CHECK(MPI_Isend(NULL, 0, MPI_BYTE, 0, TAG_WAKE, MPI_COMM_SELF, &request));
  MPI_CHECK(MPI_Request_free(&request));
}

/* Post a self-receive to wake the progress thread from MPI_Waitsome(). */
static MPI_Request post_wakeup_receive(void) {
  MPI_Request request;
  MPI_CHECK(MPI_Irecv(NULL, 0, MPI_BYTE, 0, TAG_WAKE, MPI_COMM_SELF, &request));
  return request;
}

/* Queue a send or receive for the progress thread. */
static void enqueue_operation(const P2POp *op) {
  /* The free list and both pending queues share this lock. */
  MUTEX_LOCK(&p2p_queue.queue_lock);

  /* Refill the free list when empty. Keep each block until shutdown. */
  if (!p2p_queue.free_head) {
    P2POpBlock *block = malloc(sizeof(*block));
    if (!block) FATAL_OP(op, MPI_SUCCESS, "Cannot allocate transfer descriptors.");
    block->next = p2p_queue.blocks;
    p2p_queue.blocks = block;
    const size_t count = sizeof(block->operations) / sizeof(*block->operations);
    for (size_t i = 0; i < count; ++i) {
      block->operations[i].next = p2p_queue.free_head;
      p2p_queue.free_head = &block->operations[i];
    }
  }

  /* Copy the caller's stack descriptor into a free slot. The caller owns
   * the data buffer and must keep it valid until the transfer completes. */
  P2POp *queued_op = p2p_queue.free_head;
  p2p_queue.free_head = queued_op->next;
  *queued_op = *op;

  /* Append in submission order. Separate queues let the progress thread
   * post receives even when the send window is full. */
  P2POp **head, **tail;
  head = (op->type == REQ_SEND) ? &p2p_queue.send_head : &p2p_queue.recv_head;
  tail = (op->type == REQ_SEND) ? &p2p_queue.send_tail : &p2p_queue.recv_tail;
  if (*tail != NULL) (*tail)->next = queued_op;
  else *head = queued_op;
  *tail = queued_op;
  MUTEX_UNLOCK(&p2p_queue.queue_lock);

  /* Wake the progress thread if it is blocked in MPI_Waitsome(). */
  send_wakeup();
}

/* -------------------------------------------------------------------------- *
 * Message context creation */

SMPIMessageContext smpi_create_message_context(void) {
  if (pthread_equal(global_thread, pthread_self()))
    FATAL("Cannot create a message context on the progress thread.");

  struct SMPIMessageContextImpl *ctx = calloc(1, sizeof(*ctx));
  if (ctx == NULL) FATAL("Cannot allocate a message context.");
  ctx->ordinary = MPI_COMM_NULL;

  /* All ranks must duplicate communicators in the same order. */
  MPI_CHECK(MPI_Comm_dup(MPI_COMM_WORLD, &ctx->ordinary));
  return ctx;
}

/* -------------------------------------------------------------------------- *
 * Point-to-point communication */

 typedef struct P2PMPIRequests {
  /* MPI Send/Recv Request Table for MPI_Waitsome(). */
  MPI_Request *mpi_reqs;
  P2POp **metadata;
  int *indices;
  MPI_Status *statuses;

  /* pending is the span passed to MPI, including any unused slots. */
  /* Slots below first_free are occupied. */
  int capacity, first_free, pending;  
  int inflight_send_count, inflight_recv_count;

  /* Completed operation descriptors held for re-use. */
  P2POp *recycled_head, *recycled_tail;
} P2PMPIRequests;
static P2PMPIRequests p2p_reqs = {0};

static void p2p_request_add(MPI_Request req, P2POp *op) {
  /* Find first free slot starting at first_free. */
  int i = p2p_reqs.first_free;
  while (i < p2p_reqs.pending && p2p_reqs.mpi_reqs[i] != MPI_REQUEST_NULL)
    ++i;

  /* Grow the request array if needed. */
  if (i == p2p_reqs.capacity) {
    p2p_reqs.capacity = i ? i * 2 : 256;  /* Default 256 starting capacity. */
    REALLOC_PTR(&p2p_reqs.mpi_reqs, p2p_reqs.capacity);
    REALLOC_PTR(&p2p_reqs.metadata, p2p_reqs.capacity);
    REALLOC_PTR(&p2p_reqs.indices, p2p_reqs.capacity);
    REALLOC_PTR(&p2p_reqs.statuses, p2p_reqs.capacity);
  }

  if (i == p2p_reqs.pending) ++p2p_reqs.pending;
  p2p_reqs.mpi_reqs[i] = req;
  p2p_reqs.metadata[i] = op;
  p2p_reqs.first_free = i + 1;
}

static void p2p_post_queued_transfers(P2POp **head, P2POp **tail,
                                      int *inflight_count, int window) {
  MUTEX_LOCK(&p2p_queue.queue_lock);

  /* Return all completed operations descriptors under the existing queue lock. */
  if (p2p_reqs.recycled_head) {
    p2p_reqs.recycled_tail->next = p2p_queue.free_head;
    p2p_queue.free_head = p2p_reqs.recycled_head;
    p2p_reqs.recycled_head = p2p_reqs.recycled_tail = NULL;
  }

  /* Detach operations to process from the queue. */
  P2POp *op, *ops = NULL, *ops_tail = NULL;
  int nr_ops = 0;
  while (nr_ops < window - *inflight_count && (op = *head) != NULL) {
    *head = op->next;
    if (ops == NULL) ops = op;
    ops_tail = op;
    ++nr_ops;
  }
  if (*head == NULL) *tail = NULL;
  if (ops_tail != NULL) ops_tail->next = NULL;

  MUTEX_UNLOCK(&p2p_queue.queue_lock);

  /* Post the detached operations outside the queue lock. */
  for (op = ops; op != NULL; op = op->next) {
    /* Select the MPI message context */
    int peer_rank = op->envelope.peer_rank, tag = op->envelope.message_tag;
    const SMPIMessageContext ctx = op->envelope.message_context;
    MPI_Comm comm = (ctx == NULL) ? MPI_COMM_WORLD : ctx->ordinary;
    MPI_Request request;

    /* Use MPI_BYTE directly for ordinary messages up to INT_MAX bytes. */
    /* Larger messages require a derived datatype to bypass MPI's int limit. */
    int count;
    MPI_Datatype type = MPI_BYTE;
    size_t len = op->length;
    if (len <= INT_MAX) {
      count = (int)len;
    } else {
      MPI_Datatype block;
      MPI_CHECK_OP(op, MPI_Type_contiguous(INT_MAX, MPI_BYTE, &block));

      const int sizes[2] = {(int)(len / INT_MAX), (int)(len % INT_MAX)};
      const MPI_Aint offsets[2] = {0, (MPI_Aint)(len - len % INT_MAX)};
      const MPI_Datatype types[2] = {block, MPI_BYTE};

      MPI_CHECK_OP(op, MPI_Type_create_struct(2, sizes, offsets, types, &type));
      MPI_CHECK_OP(op, MPI_Type_free(&block));
      MPI_CHECK_OP(op, MPI_Type_commit(&type));
      count = 1;
    }

    /* Call the corresponding async MPI request. */
    if (op->type == REQ_RECV_DATA) {
      MPI_CHECK_OP(op, MPI_Irecv(op->data, count, type, peer_rank, tag, comm, &request));
      ++p2p_reqs.inflight_recv_count;
    } else {
      MPI_CHECK_OP(op, MPI_Isend(op->data, count, type, peer_rank, tag, comm, &request));
      ++p2p_reqs.inflight_send_count;
    }

    /* Free the temporary type if needed, and ready the request for MPI. */
    if (type != MPI_BYTE) MPI_CHECK_OP(op, MPI_Type_free(&type));
    p2p_request_add(request, op);
  }
}

/* Dedicated worker thread to progress transfers. */
static void *progress_worker_thread_cb(void *arg) {
  (void)arg;

  P2POp wake = {.type = REQ_WAKE_UP};
  p2p_request_add(post_wakeup_receive(), &wake);

  /* Main progress worker thread. */
  while (!shutdown_requested) {

    /* Process read requests within the receive window. */
    p2p_post_queued_transfers(&p2p_queue.recv_head, &p2p_queue.recv_tail,
                              &p2p_reqs.inflight_recv_count, global_recv_window);

    /* Process all sends within the send window. */
    p2p_post_queued_transfers(&p2p_queue.send_head, &p2p_queue.send_tail,
                             &p2p_reqs.inflight_send_count, global_send_window);

    /* Wait for an MPI completion or a wake-up notification. */
    int num_completed;
    const int rc =
        MPI_Waitsome(p2p_reqs.pending, p2p_reqs.mpi_reqs,
                     &num_completed, p2p_reqs.indices,
                     p2p_reqs.statuses);
    if (rc != MPI_SUCCESS) {
      /* Report the specific failed request if possible. */
      if (rc == MPI_ERR_IN_STATUS) {
        for (int k = 0; k < num_completed; ++k) {
          const int code = p2p_reqs.statuses[k].MPI_ERROR;
          if (code != MPI_SUCCESS && code != MPI_ERR_PENDING) {
            const int i = p2p_reqs.indices[k];
            FATAL_OP(p2p_reqs.metadata[i], code, "MPI_Waitsome failed.");
          }
        }
      }
      FATAL_OP(NULL, rc, "MPI_Waitsome failed.");
    }

    /* Only the wake-up is reposted during this pass. Reuse its own slot so
     * no other completion's metadata can be overwritten. */
    for (int k = 0; k < num_completed; ++k) {
      const int i = p2p_reqs.indices[k];
      P2POp *op = p2p_reqs.metadata[i];
      switch (op->type) {
        case REQ_WAKE_UP:
          p2p_reqs.mpi_reqs[i] = post_wakeup_receive();
          atomic_store(&p2p_queue.wakeup_pending_flag, 0);
          continue;

        case REQ_SEND:
          --p2p_reqs.inflight_send_count;
          break;

        case REQ_RECV_DATA: {
          --p2p_reqs.inflight_recv_count;
          MPI_Count bytes;
          MPI_CHECK_OP(op, MPI_Get_elements_x(&p2p_reqs.statuses[k],
                                               MPI_BYTE, &bytes));
          op->length = (size_t)bytes;
          break;
        }
      }

      /* Clear the request and call the supplied transfer callback. */
      p2p_reqs.metadata[i] = NULL;
      if (i < p2p_reqs.first_free) p2p_reqs.first_free = i;
      if (op->transfer_cb) op->transfer_cb(op->data, op->length, op->cb_data);

      /* Recycle the descriptor after any completion callback returns. */
      if (!p2p_reqs.recycled_head) p2p_reqs.recycled_tail = op;
      op->next = p2p_reqs.recycled_head;
      p2p_reqs.recycled_head = op;
    }

    /* Exclude trailing holes from the next wait without moving requests. */
    while (p2p_reqs.pending > 1 &&
           p2p_reqs.mpi_reqs[p2p_reqs.pending - 1] == MPI_REQUEST_NULL)
      --p2p_reqs.pending;
  } /* Thread loop */

  /* CLEANUP: Cancel the idle wake-up receive and free resources. */
  for (int i = 0; i < p2p_reqs.pending; ++i) {
    if (p2p_reqs.mpi_reqs[i] == MPI_REQUEST_NULL) continue;
    MPI_CHECK(MPI_Cancel(&p2p_reqs.mpi_reqs[i]));
    MPI_CHECK(MPI_Wait(&p2p_reqs.mpi_reqs[i], MPI_STATUS_IGNORE));
  }
  free(p2p_reqs.statuses);
  free(p2p_reqs.indices);
  free(p2p_reqs.metadata);
  free(p2p_reqs.mpi_reqs);
  p2p_reqs = (P2PMPIRequests){0};
  return NULL;
}

/* -------------------------------------------------------------------------- *
 * Asynchronous send and recv.
 */
void smpi_send(SMPIEnvelope envelope, void *data, size_t length,
               SMPITransferCB transfer_cb, void *cb_data) {
  P2POp op = {.type = REQ_SEND,
                     .envelope = envelope,
                     .data = data,
                     .length = length,
                     .transfer_cb = transfer_cb,
                     .cb_data = cb_data};
  enqueue_operation(&op);
}

void smpi_recv(SMPIEnvelope envelope, void *data, size_t length,
               SMPITransferCB transfer_cb, void *cb_data) {
  P2POp op = {.type = REQ_RECV_DATA,
                     .envelope = envelope,
                     .data = data,
                     .length = length,
                     .transfer_cb = transfer_cb,
                     .cb_data = cb_data};
  enqueue_operation(&op);
}

/* -------------------------------------------------------------------------- *
 * Synchronous send and recv. */

static void synchronous_transfer_cb(void *data, size_t length, void *cb_data) {
  (void)data;
  (void)length;
  if (sem_post(cb_data) != 0) FATAL("sem_post failed: %s", strerror(errno));
}

static void wait_for_synchronous_completion(sem_t *completion) {
  while (sem_wait(completion) != 0)
    if (errno != EINTR) FATAL("sem_wait failed: %s", strerror(errno));
  if (sem_destroy(completion) != 0)
    FATAL("sem_destroy failed: %s", strerror(errno));
}

void smpi_send_wait(SMPIEnvelope envelope, void *data, size_t length) {
  if (pthread_equal(global_thread, pthread_self()))
    FATAL("Cannot wait for a send (peer %d tag %d bytes %zu).",
          envelope.peer_rank, envelope.message_tag, length);
  sem_t completion;
  if (sem_init(&completion, 0, 0) != 0)
    FATAL("sem_init failed: %s", strerror(errno));
  smpi_send(envelope, data, length, synchronous_transfer_cb, &completion);
  wait_for_synchronous_completion(&completion);
}

void smpi_recv_wait(SMPIEnvelope envelope, void *data, size_t length) {
  if (pthread_equal(global_thread, pthread_self()))
    FATAL("Cannot wait for a receive (peer %d tag %d bytes %zu).",
          envelope.peer_rank, envelope.message_tag, length);
  sem_t completion;
  if (sem_init(&completion, 0, 0) != 0)
    FATAL("sem_init failed: %s", strerror(errno));
  smpi_recv(envelope, data, length, synchronous_transfer_cb, &completion);
  wait_for_synchronous_completion(&completion);
}

/* -------------------------------------------------------------------------- *
 * Batch processing */

static void batch_transfer_cb(void *data, size_t length, void *cb_data) {
  (void)data;
  (void)length;
  SMPIBatch *batch = cb_data;
  MUTEX_LOCK(&batch->mutex);
  if (--batch->pending == 0) {
    const int rc = pthread_cond_signal(&batch->done);
    if (rc != 0) FATAL("pthread_cond_signal failed: %s", strerror(rc));
  }
  MUTEX_UNLOCK(&batch->mutex);
}

void smpi_batch_send(SMPIBatch *batch, SMPIEnvelope envelope, void *data,
                     size_t length) {
  if (batch == NULL)
    FATAL("Missing batch for send to rank %d, tag %d, bytes %zu.",
          envelope.peer_rank, envelope.message_tag, length);
  MUTEX_LOCK(&batch->mutex);
  ++batch->pending;
  MUTEX_UNLOCK(&batch->mutex);
  smpi_send(envelope, data, length, batch_transfer_cb, batch);
}

void smpi_batch_recv(SMPIBatch *batch, SMPIEnvelope envelope, void *data,
                     size_t length) {
  if (batch == NULL)
    FATAL("Missing batch for receive from rank %d, tag %d, bytes %zu.",
          envelope.peer_rank, envelope.message_tag, length);
  MUTEX_LOCK(&batch->mutex);
  ++batch->pending;
  MUTEX_UNLOCK(&batch->mutex);
  smpi_recv(envelope, data, length, batch_transfer_cb, batch);
}

void smpi_batch_wait(SMPIBatch *batch) {
  MUTEX_LOCK(&batch->mutex);
  while (batch->pending > 0) {
    const int rc = pthread_cond_wait(&batch->done, &batch->mutex);
    if (rc != 0) FATAL("pthread_cond_wait failed: %s", strerror(rc));
  }
  MUTEX_UNLOCK(&batch->mutex);
}

/* -------------------------------------------------------------------------- *
 * Collective communication - Executes directly on the calling thread. */

/* Block the caller until all ranks have entered the barrier. */
void smpi_barrier(void) { MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD)); }

/* Broadcast bytes from the root on the calling thread. */
void smpi_bcast(void *data, size_t bytes, int root) {
  MPI_CHECK_MSG( MPI_Bcast(data, (int)bytes, MPI_BYTE, root, MPI_COMM_WORLD),
                 "MPI_Bcast failed (root %d, bytes %zu).", root, bytes);
}

/* Collect one block per rank on root. */
void smpi_gather(const void *send_data, void *recv_data,
                 size_t bytes_per_rank, int root) {
  const int n = (int)bytes_per_rank;
  MPI_CHECK_MSG(
      MPI_Gather(send_data, n, MPI_BYTE, recv_data, n, MPI_BYTE, root, MPI_COMM_WORLD),
      "MPI_Gather failed (root %d, bytes per rank %zu).", root, bytes_per_rank);
}

/* Collect one block per rank on every rank. */
void smpi_allgather(const void *send_data, void *recv_data, size_t bytes_per_rank) {
  const int n = (int)bytes_per_rank;
  MPI_CHECK_MSG(
      MPI_Allgather(send_data, n, MPI_BYTE, recv_data, n, MPI_BYTE, MPI_COMM_WORLD),
      "MPI_Allgather failed (bytes per rank %zu).", bytes_per_rank);
}

/* Exchange one block per destination in rank order. */
void smpi_alltoall(const void *send_data, void *recv_data,
                   size_t bytes_per_rank) {
  const int m = (int)bytes_per_rank;
  MPI_CHECK_MSG(
      MPI_Alltoall(send_data, m, MPI_BYTE, recv_data, m, MPI_BYTE, MPI_COMM_WORLD),
      "MPI_Alltoall failed (bytes per rank %zu).", bytes_per_rank);
}

/* Each reduction callback needs its own datatype handle, even when two
 * element sizes match. Entries are immutable after publication and live
 * until the job exits. Ordinary exchanges use a NULL callback. */
struct element_type {
  size_t size;
  SMPIReduceCB reduce_cb;
  MPI_Datatype datatype;
  struct element_type *next;
};

static _Atomic(struct element_type *) element_types;
static MPI_Op custom_op = MPI_OP_NULL;

/* Dispatch through the datatype supplied by MPI without taking the cache
 * lock. MPI can invoke this callback while another thread is creating a type.
 */
static void custom_reduce(void *input, void *inout, int *count,
                          MPI_Datatype *datatype) {
  const struct element_type *entry = atomic_load(&element_types);
  while (entry && entry->datatype != *datatype) entry = entry->next;
  if (!entry || !entry->reduce_cb)
    FATAL("Unknown custom reduction datatype (count %d).", *count);
  entry->reduce_cb(input, inout, (size_t)*count);
}

/* Commit each distinct element layout and reduction operation on first use. */
static MPI_Datatype element_datatype(size_t element_size, SMPIReduceCB reduce_cb) {
  static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  if (element_size == 1 && !reduce_cb) return MPI_BYTE;

  MUTEX_LOCK(&lock);
  struct element_type *head = atomic_load(&element_types);
  struct element_type *entry = head;
  while (entry && (entry->size != element_size || entry->reduce_cb != reduce_cb))
    entry = entry->next;
  if (!entry) {
    entry = malloc(sizeof(*entry));
    if (!entry) FATAL("Cannot cache datatype for %zu bytes.", element_size);
    entry->size = element_size;
    entry->reduce_cb = reduce_cb;
    MPI_CHECK(MPI_Type_contiguous((int)element_size, MPI_BYTE, &entry->datatype));
    MPI_CHECK(MPI_Type_commit(&entry->datatype));
    if (reduce_cb && custom_op == MPI_OP_NULL)
      MPI_CHECK(MPI_Op_create(custom_reduce, /*commute=*/1, &custom_op));
    entry->next = head;
    atomic_store(&element_types, entry);
  }
  MUTEX_UNLOCK(&lock);
  return entry->datatype;
}

void smpi_gatherv(const void *send_data, void *recv_data, const int *counts,
                  const int *offsets, size_t element_size, int root) {
  if (global_rank == root) {
    if (send_data == recv_data) send_data = MPI_IN_PLACE;
  } else {
    recv_data = NULL;
  }

  const MPI_Datatype type = element_datatype(element_size, NULL);
  const int count = counts[global_rank];
  MPI_CHECK_MSG(
      MPI_Gatherv(send_data, count, type, recv_data, counts, offsets, type, root, MPI_COMM_WORLD),
      "MPI_Gatherv failed (root %d, count %d, element size %zu).",
      root, count, element_size);
}

void smpi_allgatherv(const void *send_data, void *recv_data, const int *counts,
                     const int *offsets, size_t element_size) {
  if (send_data && send_data == recv_data) send_data = MPI_IN_PLACE;

  const MPI_Datatype type = element_datatype(element_size, NULL);
  const int count = counts[global_rank];
  MPI_CHECK_MSG(
      MPI_Allgatherv(send_data, count, type, recv_data, counts, offsets, type, MPI_COMM_WORLD),
      "MPI_Allgatherv failed (count %d, element size %zu).",
      count, element_size);
}

void smpi_alltoallv(const void *send_data, const int *send_counts,
                     const int *send_offsets, void *recv_data,
                     const int *recv_counts, const int *recv_offsets,
                     size_t element_size) {
  const MPI_Datatype type = element_datatype(element_size, NULL);
  MPI_CHECK_MSG(
      MPI_Alltoallv(send_data, send_counts, send_offsets, type, recv_data,
                    recv_counts, recv_offsets, type, MPI_COMM_WORLD),
      "MPI_Alltoallv failed (element size %zu).", element_size);
}

/* Match the underlying unsigned type of size_t on this platform. */
#define SMPI_SIZE_T                              \
  _Generic((size_t)0,                            \
           unsigned int: MPI_UNSIGNED,           \
           unsigned long: MPI_UNSIGNED_LONG,     \
           unsigned long long: MPI_UNSIGNED_LONG_LONG)

/* Index the MPI handles by SMPIDataType and SMPIReductionOp. */
static const MPI_Datatype reduction_types[] = {
    [SMPI_CHAR] = MPI_CHAR,
    [SMPI_SIGNED_CHAR] = MPI_SIGNED_CHAR,
    [SMPI_INT] = MPI_INT,
    [SMPI_LONG_LONG] = MPI_LONG_LONG_INT,
    [SMPI_FLOAT] = MPI_FLOAT,
    [SMPI_DOUBLE] = MPI_DOUBLE};

static const MPI_Op reduction_ops[] = {
    [SMPI_SUM] = MPI_SUM,
    [SMPI_MIN] = MPI_MIN,
    [SMPI_MAX] = MPI_MAX,
    [SMPI_BOR] = MPI_BOR};

void smpi_allreduce(const void *send_data, void *recv_data, size_t count,
                    SMPIDataType type, SMPIReductionOp op) {
  if (send_data == recv_data) send_data = MPI_IN_PLACE;

  MPI_CHECK_MSG(
      MPI_Allreduce(send_data, recv_data, (int)count, reduction_types[type],
                    reduction_ops[op], MPI_COMM_WORLD),
      "MPI_Allreduce failed (count %zu, type %d, op %d).", count, type, op);
}

void smpi_reduce(const void *send_data, void *recv_data, size_t count,
                 SMPIDataType type, SMPIReductionOp op, int root) {
  if (global_rank != root) recv_data = NULL;
  else if (send_data == recv_data) send_data = MPI_IN_PLACE;

  MPI_CHECK_MSG(
      MPI_Reduce(send_data, recv_data, (int)count, reduction_types[type],
                 reduction_ops[op], root, MPI_COMM_WORLD),
      "MPI_Reduce failed (root %d, count %zu, type %d, op %d).",
      root, count, type, op);
}

void smpi_allreduce_custom(const void *send_data, void *recv_data,
                           size_t count, size_t element_size,
                           SMPIReduceCB reduce_cb) {
  const MPI_Datatype type = element_datatype(element_size, reduce_cb);
  if (send_data == recv_data) send_data = MPI_IN_PLACE;

  MPI_CHECK_MSG(
      MPI_Allreduce(send_data, recv_data, (int)count, type, custom_op, MPI_COMM_WORLD),
      "Custom allreduce failed (count %zu, element size %zu).",
      count, element_size);
}

void smpi_reduce_custom(const void *send_data, void *recv_data, size_t count,
                        size_t element_size, SMPIReduceCB reduce_cb, int root) {
  const MPI_Datatype type = element_datatype(element_size, reduce_cb);
  if (global_rank != root) recv_data = NULL;
  else if (send_data == recv_data) send_data = MPI_IN_PLACE;

  MPI_CHECK_MSG(
      MPI_Reduce(send_data, recv_data, (int)count, type, custom_op, root, MPI_COMM_WORLD),
      "Custom reduce failed (root %d, count %zu, element size %zu).",
      root, count, element_size);
}

void smpi_exscan_sum(const size_t *send_data, size_t *recv_data, size_t count) {
  const void *input = send_data == recv_data ? MPI_IN_PLACE : send_data;
  MPI_CHECK_MSG(
      MPI_Exscan(input, recv_data, (int)count, SMPI_SIZE_T, MPI_SUM, MPI_COMM_WORLD),
      "MPI_Exscan failed (count %zu).", count);

  /* MPI leaves rank zero's result undefined so we must set it. */
  if (global_rank == 0 && count) memset(recv_data, 0, count * sizeof(*recv_data));
}
