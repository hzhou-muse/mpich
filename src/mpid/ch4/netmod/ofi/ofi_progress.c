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

/* GPU copies of one direction, see copy_q in ofi_types.h. MPL_gpu_imemcpy makes each copy wait
 * on the previous one in its direction, so they complete in order: polling from the head and
 * stopping at the first copy not done costs time in proportion to the copies completed, not to
 * the copies pending. A poll_fn must only test its copy and finish up (it may send or add new
 * async things), so that the head always completes on its own. */
enum { COPY_Q_D2H = 0, COPY_Q_H2D = 1 };

static int copy_q_poll(int vci, int dir)
{
    MPIDI_OFI_async_t **q = &MPIDI_OFI_global.per_vci[vci].copy_q[dir];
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
    MPIDI_OFI_global.per_vci[vci].copy_q_polled[dir] = false;
    return MPIX_ASYNC_DONE;
}

static int d2h_q_poll(MPIDI_OFI_async_t * thing)
{
    return copy_q_poll((int) (intptr_t) MPIDI_OFI_async_get_state(thing), COPY_Q_D2H);
}

static int h2d_q_poll(MPIDI_OFI_async_t * thing)
{
    return copy_q_poll((int) (intptr_t) MPIDI_OFI_async_get_state(thing), COPY_Q_H2D);
}

static int copy_q_add(int vci, int dir, int (*poll_fn) (MPIDI_OFI_async_t * entry), void *state)
{
    int mpi_errno = MPI_SUCCESS;

    MPIDI_OFI_async_t *entry = MPL_malloc(sizeof(MPIDI_OFI_async_t), MPL_MEM_OTHER);
    MPIR_ERR_CHKANDJUMP(!entry, mpi_errno, MPI_ERR_OTHER, "**nomem");
    entry->poll_fn = poll_fn;
    entry->state = state;
    DL_APPEND(MPIDI_OFI_global.per_vci[vci].copy_q[dir], entry);
    if (!MPIDI_OFI_global.per_vci[vci].copy_q_polled[dir]) {
        /* first copy: start polling the queue */
        MPIDI_OFI_global.per_vci[vci].copy_q_polled[dir] = true;
        mpi_errno = MPIDI_OFI_async_add(vci, dir == COPY_Q_D2H ? d2h_q_poll : h2d_q_poll,
                                        (void *) (intptr_t) vci);
        MPIR_ERR_CHECK(mpi_errno);
    }

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

int MPIDI_OFI_async_D2H_add(int vci, int (*poll_fn) (MPIDI_OFI_async_t * entry), void *state)
{
    return copy_q_add(vci, COPY_Q_D2H, poll_fn, state);
}

int MPIDI_OFI_async_H2D_add(int vci, int (*poll_fn) (MPIDI_OFI_async_t * entry), void *state)
{
    return copy_q_add(vci, COPY_Q_H2D, poll_fn, state);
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
