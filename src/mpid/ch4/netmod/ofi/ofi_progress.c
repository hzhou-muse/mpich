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
        mirror get operations in progress) polled per progress call. The next call continues
        where this one stopped. 0 (default) polls every entry each time, which costs time in
        proportion to the queue length on every progress call.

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

/* Poll entries once each, at most MPIR_CVAR_CH4_OFI_ASYNC_POLL_MAX of them (0: all). When the
 * pass stops early, the queue is rotated so that the next pass starts with the first entry not
 * polled. An entry added during the pass, e.g. by a poll_fn, may wait for the next pass. A
 * poll_fn that ends up in progress on the same vci skips the queue instead of re-entering it. */
int MPIDI_OFI_async_progress(int vci, int *made_progress)
{
    if (MPIDI_OFI_global.per_vci[vci].async_polling) {
        return MPI_SUCCESS;
    }
    MPIDI_OFI_global.per_vci[vci].async_polling = true;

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
    if (entry && entry != *q) {
        /* stopped early: rotate so that the next pass starts at entry (utlist DL: head->prev is
         * the tail, the tail's next is NULL) */
        MPIDI_OFI_async_t *head = *q, *tail = head->prev, *newtail = entry->prev;
        tail->next = head;
        newtail->next = NULL;
        *q = entry;
    }

    MPIDI_OFI_global.per_vci[vci].async_polling = false;
    return MPI_SUCCESS;
}
