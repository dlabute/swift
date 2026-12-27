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
#ifndef SWIFT_ORDERED_QUEUE_H
#define SWIFT_ORDERED_QUEUE_H

/* A queue of items kept sorted by weight, heaviest first. Items of equal weight
 * stay in the order they were inserted. Implemented as a skip list.
 *
 * Hold the queue's lock around every call and while using a node. Inserting can
 * move the nodes in memory, so do not keep a node across an insert. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Number of lists. With 6, a node fits in one 64-byte cache line. */
#define ordered_queue_levels 6

/* An item in the queue. Only item and weight are for use outside the queue. */
typedef struct {

  /* The item, never looked at by the queue. */
  void *item;

  /* Weight of the item. Do not change it while the item is in the queue. */
  float weight;

  /* Index of the following (lighter) node on each level, 0 at the end. */
  int next[ordered_queue_levels];

  /* Index of the preceding (heavier) node on each level, 0 at the start, -1 on
   * the levels this node is not in. */
  int previous[ordered_queue_levels];
} ordered_queue_node_t;

typedef struct {

  /* All the nodes. Node 0 holds no item: it marks both ends of each list. */
  ordered_queue_node_t *nodes;

  /* Number of items in the queue. */
  int count;

  /* Number of nodes allocated, including node 0. */
  int size;

  /* Head of the linked list of free nodes, 0 if there are none. The links are
   * stored in next[0]. */
  int first_free;

  /* The last random number, used to make the next one. */
  uint32_t random_state;
} ordered_queue_t;

static inline void ordered_queue_grow(ordered_queue_t *oq, const int new_size) {

  void *new_nodes = NULL;
  if (posix_memalign(&new_nodes, 64, sizeof(ordered_queue_node_t) * new_size) !=
      0) {
    fprintf(stderr, "Failed to allocate %d ordered queue nodes.\n", new_size);
    abort();
  }

  /* Keep the existing nodes. */
  if (oq->size > 0)
    memcpy(new_nodes, oq->nodes, sizeof(ordered_queue_node_t) * oq->size);
  free(oq->nodes);
  oq->nodes = (ordered_queue_node_t *)new_nodes;

  /* Add the new nodes to the free ones. */
  for (int k = new_size - 1; k >= oq->size && k > 0; k--) {
    oq->nodes[k].next[0] = oq->first_free;
    oq->first_free = k;
  }
  oq->size = new_size;
}

static inline void ordered_queue_init(ordered_queue_t *oq,
                                      const int initial_item_count) {
  oq->nodes = NULL;
  oq->count = 0;
  oq->size = 0;
  oq->first_free = 0;
  oq->random_state = 2463534242u; /* Any number but 0. */
  ordered_queue_grow(oq, initial_item_count + 1);

  /* All lists start out empty. */
  memset(&oq->nodes[0], 0, sizeof(ordered_queue_node_t));
}

static inline void ordered_queue_clean(ordered_queue_t *oq) {
  free(oq->nodes);
  oq->nodes = NULL;
  oq->count = 0;
  oq->size = 0;
  oq->first_free = 0;
}

static inline void ordered_queue_insert(ordered_queue_t *oq, void *item,
                                        const float weight) {

  /* Take a free node. */
  if (oq->first_free == 0) ordered_queue_grow(oq, 2 * oq->size);
  ordered_queue_node_t *nodes = oq->nodes;
  const int new_node = oq->first_free;
  oq->first_free = nodes[new_node].next[0];
  nodes[new_node].item = item;
  nodes[new_node].weight = weight;

  /* Get the next random number. */
  uint32_t random = oq->random_state;
  random ^= random << 13;
  random ^= random >> 17;
  random ^= random << 5;
  oq->random_state = random;

  /* Pick the top level for this item: each level up is 4 times less likely. */
  int top_level = 0;
  while (top_level < ordered_queue_levels - 1 && (random & 3) == 0) {
    top_level++;
    random >>= 2;
  }

  /* Search from the shortest list down to the full one. */
  int before = 0;
  for (int level = ordered_queue_levels - 1; level >= 0; level--) {

    /* Step past all items that go ahead of the new one. */
    int after = nodes[before].next[level];
    while (after != 0 && nodes[after].weight >= weight) {
      before = after;
      after = nodes[before].next[level];
    }

    /* Link the new item in on the levels it belongs to. */
    if (level <= top_level) {
      nodes[new_node].previous[level] = before;
      nodes[new_node].next[level] = after;
      nodes[before].next[level] = new_node;
      nodes[after].previous[level] = new_node;
    } else {
      nodes[new_node].previous[level] = -1;
    }
  }

  oq->count++;
}

static inline ordered_queue_node_t *ordered_queue_first(
    const ordered_queue_t *oq) {
  const int first = oq->nodes[0].next[0];
  return first != 0 ? &oq->nodes[first] : NULL;
}

static inline ordered_queue_node_t *ordered_queue_next(
    const ordered_queue_t *oq, const ordered_queue_node_t *node) {
  const int next = node->next[0];
  return next != 0 ? &oq->nodes[next] : NULL;
}

static inline void ordered_queue_remove(ordered_queue_t *oq,
                                        ordered_queue_node_t *node) {

  ordered_queue_node_t *nodes = oq->nodes;

  /* Unlink the node from every level it is in. */
  for (int level = 0;
       level < ordered_queue_levels && node->previous[level] != -1; level++) {
    nodes[node->previous[level]].next[level] = node->next[level];
    nodes[node->next[level]].previous[level] = node->previous[level];
  }

  /* Put the node at the head of the free ones. */
  node->next[0] = oq->first_free;
  oq->first_free = (int)(node - nodes);
  oq->count--;
}

#endif /* SWIFT_ORDERED_QUEUE_H */
