/*
 * Copyright (C) by Argonne National Laboratory
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mpidimpl.h"
#include "ofi_impl.h"
#include "ofi_events.h"

/*
=== BEGIN_MPI_T_CVAR_INFO_BLOCK ===

cvars:
    - name        : MPIR_CVAR_CH4_OFI_ASYNC_POLL_MAX
      category    : CH4_OFI
      type        : int
      default     : 0
      class       : none
      verbosity   : MPI_T_VERBOSITY_USER_BASIC
      scope       : MPI_T_SCOPE_LOCAL
      description : >-
        Maximum number of entries of the OFI netmod async queue (pipeline, rendezvous and
        mirror get operations in progress) polled per progress call, from the head of the
        queue (the oldest). Later entries wait until earlier ones complete. 0 (default) polls
        every entry each time, which costs time in proportion to the queue length on every
        progress call.

=== END_MPI_T_CVAR_INFO_BLOCK ===
*/

int MPIDI_OFI_progress_uninlined(int vci)
{
    int made_progress;
    return MPIDI_NM_progress(vci, &made_progress);
}

long MPIDI_OFI_async_q_len, MPIDI_OFI_async_q_max, MPIDI_OFI_async_polls;   /* TEST-ONLY */

int MPIDI_OFI_async_add(int vci, int (*poll_fn) (MPIDI_OFI_async_t * entry), void *state)
{
    int mpi_errno = MPI_SUCCESS;

    MPIDI_OFI_async_t *entry = MPL_malloc(sizeof(MPIDI_OFI_async_t), MPL_MEM_OTHER);
    MPIR_ERR_CHKANDJUMP(!entry, mpi_errno, MPI_ERR_OTHER, "**nomem");
    entry->poll_fn = poll_fn;
    entry->state = state;
    DL_APPEND(MPIDI_OFI_global.per_vci[vci].async_q, entry);
    if (++MPIDI_OFI_async_q_len > MPIDI_OFI_async_q_max)
        MPIDI_OFI_async_q_max = MPIDI_OFI_async_q_len;

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

/* GPU copies on the in-order engine, see inorder_q in ofi_types.h. Copies issued with
 * MPL_GPU_ENGINE_TYPE_IN_ORDER complete in the order they were submitted, so polling from the head
 * and stopping at the first copy not done costs one unfinished query per pass (~1 us each with
 * ZE), not one per pending copy. A poll_fn must only test its copy and finish up (it may send or
 * add new async things), so that the head always completes on its own. */
static int inorder_q_poll(MPIDI_OFI_async_t * thing)
{
    int vci = (int) (intptr_t) MPIDI_OFI_async_get_state(thing);
    MPIDI_OFI_async_t **q = &MPIDI_OFI_global.per_vci[vci].inorder_q;
    while (*q) {
        MPIDI_OFI_async_t *entry = *q;
        MPIDI_OFI_async_polls++;
        if (entry->poll_fn(entry) != MPIX_ASYNC_DONE) {
            return MPIX_ASYNC_NOPROGRESS;
        }
        DL_DELETE(*q, entry);
        MPL_free(entry);
    }
    /* empty: this entry leaves async_q; the next add puts it back */
    MPIDI_OFI_global.per_vci[vci].inorder_q_polled = false;
    return MPIX_ASYNC_DONE;
}

int MPIDI_OFI_async_inorder_add(int vci, int (*poll_fn) (MPIDI_OFI_async_t * entry), void *state)
{
    int mpi_errno = MPI_SUCCESS;

    MPIDI_OFI_async_t *entry = MPL_malloc(sizeof(MPIDI_OFI_async_t), MPL_MEM_OTHER);
    MPIR_ERR_CHKANDJUMP(!entry, mpi_errno, MPI_ERR_OTHER, "**nomem");
    entry->poll_fn = poll_fn;
    entry->state = state;
    DL_APPEND(MPIDI_OFI_global.per_vci[vci].inorder_q, entry);
    if (!MPIDI_OFI_global.per_vci[vci].inorder_q_polled) {
        /* first copy: start polling the queue */
        MPIDI_OFI_global.per_vci[vci].inorder_q_polled = true;
        mpi_errno = MPIDI_OFI_async_add(vci, inorder_q_poll, (void *) (intptr_t) vci);
        MPIR_ERR_CHECK(mpi_errno);
    }

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

/* Poll entries once each from the head of the queue, at most MPIR_CVAR_CH4_OFI_ASYNC_POLL_MAX of
 * them (0: all). An entry added during the pass, e.g. by a poll_fn, may wait for the next pass. A
 * poll_fn that ends up in progress on the same vci skips the queue instead of re-entering it. */
int MPIDI_OFI_async_progress(int vci, int *made_progress)
{
    if (MPIDI_OFI_global.per_vci[vci].async_polling) {
        return MPI_SUCCESS;
    }
    MPIDI_OFI_global.per_vci[vci].async_polling = true;

    void MPIDI_OFI_mirror_pass_begin(void);     /* TEST-ONLY */
    void MPIDI_OFI_mirror_pass_end(void);
    MPIDI_OFI_mirror_pass_begin();
    MPIDI_OFI_async_t **q = &MPIDI_OFI_global.per_vci[vci].async_q;
    int max = MPIR_CVAR_CH4_OFI_ASYNC_POLL_MAX;
    int n = 0;
    MPIDI_OFI_async_t *entry = *q;
    while (entry && (max <= 0 || n < max)) {
        MPIDI_OFI_async_t *next = entry->next;
        n++;
        MPIDI_OFI_async_polls++;
        if (entry->poll_fn(entry) == MPIX_ASYNC_DONE) {
            MPIDI_OFI_async_q_len--;
            DL_DELETE(*q, entry);
            MPL_free(entry);
            *made_progress = 1;
        }
        entry = next;
    }

    MPIDI_OFI_mirror_pass_end();
    MPIDI_OFI_global.per_vci[vci].async_polling = false;
    return MPI_SUCCESS;
}
