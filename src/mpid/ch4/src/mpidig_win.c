/*
 * Copyright (C) by Argonne National Laboratory
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mpidimpl.h"
#include "mpidch4r.h"
#include "mpidig_win.h"

enum {
    SHM_WIN_OPTIONAL,
    SHM_WIN_REQUIRED,
};

static void parse_info_accu_ops_str(const char *str, uint32_t * ops_ptr);
static void get_info_accu_ops_str(uint32_t val, char *buf, size_t maxlen);
static int win_set_info(MPIR_Win * win, MPIR_Info * info, bool is_init);
static int win_init(MPI_Aint length, int disp_unit, MPIR_Win ** win_ptr, MPIR_Info * info,
                    MPIR_Comm * comm_ptr, int create_flavor, int model);
static int win_finalize(MPIR_Win ** win_ptr);
static int win_shm_alloc_impl(MPI_Aint size, int disp_unit, MPIR_Comm * comm_ptr, void **base_ptr,
                              MPIR_Win ** win_ptr, int shm_option);

static void parse_info_accu_ops_str(const char *str, uint32_t * ops_ptr)
{
    uint32_t ops = 0;
    char *value, *token, *savePtr = NULL;

    value = (char *) str;
    /* str can never be NULL. */
    MPIR_Assert(value);

    /* handle special value */
    if (!strncmp(value, "none", strlen("none"))) {
        *ops_ptr = 0;
        return;
    } else if (!strncmp(value, "any_op", strlen("any_op"))) {
        /* add all ops */
        int op_index;
        for (op_index = 0; op_index < MPIDIG_ACCU_NUM_OP; op_index++)
            ops |= (1 << op_index);
        *ops_ptr = ops;
        return;
    }

    token = (char *) strtok_r(value, ",", &savePtr);
    while (token != NULL) {
        /* Use OP_NULL for special cswap */
        if (!strncmp(token, "cswap", strlen("cswap")) ||
            !strncmp(token, "compare_and_swap", strlen("compare_and_swap"))) {
            ops |= (1 << MPIDIU_win_acc_op_get_index(MPI_OP_NULL));
        } else {
            /* search other reduce op by short name */
            MPI_Op op = MPIR_Op_builtin_search_by_shortname(token);
            MPIR_Assert(op != MPI_OP_NULL);
            ops |= (1 << MPIDIU_win_acc_op_get_index(op));
        }

        token = (char *) strtok_r(NULL, ",", &savePtr);
    }

    /* update info only when any valid value is set */
    if (ops)
        *ops_ptr = ops;
}

static void get_info_accu_ops_str(uint32_t val, char *buf, size_t maxlen)
{
    int c = 0, op_index;
    for (op_index = 0; op_index < MPIDIG_ACCU_NUM_OP; op_index++) {
        if (val & (1 << op_index)) {
            MPIR_Assert(c < maxlen);
            if (op_index == 0) {
                c += snprintf(buf + c, maxlen - c, "%scswap", (c > 0) ? "," : "");
            } else {
                MPI_Op op = MPIDIU_win_acc_get_op(op_index);
                const char *short_name = MPIR_Op_builtin_get_shortname(op);
                c += snprintf(buf + c, maxlen - c, "%s%s", (c > 0) ? "," : "", short_name);
            }
        }
    }

    if (c == 0)
        strncpy(buf, "none", maxlen);
}

static void parse_info_perf_preference_str(const char *str, int *preference_ptr)
{
    int preference = 0;
    char *value, *token, *savePtr = NULL;

    value = (char *) str;
    /* str can never be NULL. */
    MPIR_Assert(value);

    token = (char *) strtok_r(value, ",", &savePtr);
    while (token != NULL) {
        if (!strncmp(token, "lat", strlen("lat"))) {
            preference |= (1 << MPIDIG_RMA_LAT_PREFERRED);
        } else if (!strncmp(token, "mr", strlen("mr"))) {
            preference |= (1 << MPIDIG_RMA_MR_PREFERRED);
        }

        token = (char *) strtok_r(NULL, ",", &savePtr);
    }

    /* update info only when any valid value is set */
    if (preference)
        *preference_ptr = preference;
}

static void get_info_perf_preference_str(int val, char *buf, size_t maxlen)
{
    int c = 0;

    if (val & (1 << MPIDIG_RMA_LAT_PREFERRED)) {
        c += snprintf(buf, maxlen, "lat");
    }
    if (val & (1 << MPIDIG_RMA_MR_PREFERRED)) {
        MPIR_Assert(c < maxlen);
        c += snprintf(buf + c, maxlen - c, "%smr", (c > 0) ? "," : "");
    }
}

static void update_winattr_after_set_info(MPIR_Win * win)
{
    if (MPIDIG_WIN(win, info_args).disable_shm_accumulate)
        MPIDI_WIN(win, winattr) |= MPIDI_WINATTR_ACCU_NO_SHM;
    else
        MPIDI_WIN(win, winattr) &= ~((unsigned) MPIDI_WINATTR_ACCU_NO_SHM);

    if (MPIDIG_WIN(win, info_args).accumulate_ops == MPIDIG_ACCU_SAME_OP_NO_OP)
        MPIDI_WIN(win, winattr) |= MPIDI_WINATTR_ACCU_SAME_OP_NO_OP;
    else
        MPIDI_WIN(win, winattr) &= ~((unsigned) MPIDI_WINATTR_ACCU_SAME_OP_NO_OP);

    if ((MPIDIG_WIN(win, info_args).perf_preference & (1 << MPIDIG_RMA_LAT_PREFERRED)) &&
        !(MPIDIG_WIN(win, info_args).perf_preference & (1 << MPIDIG_RMA_MR_PREFERRED))) {
        MPIDI_WIN(win, winattr) &= ~((unsigned) MPIDI_WINATTR_MR_PREFERRED);
    } else {
        MPIDI_WIN(win, winattr) |= MPIDI_WINATTR_MR_PREFERRED;
    }
}

#define INFO_GET_BOOL(info, key, var) do { \
    const char *_val = MPIR_Info_lookup(info, key); \
    if (_val) { \
        if (!strcmp(_val, "true")) \
            var = 1; \
        else if (!strcmp(_val, "false")) \
            var = 0; \
    } \
} while (0)

static int win_set_info(MPIR_Win * win, MPIR_Info * info, bool is_init)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_FUNC_ENTER;

    const char *val;

    INFO_GET_BOOL(info, "no_locks", MPIDIG_WIN(win, info_args).no_locks);

    val = MPIR_Info_lookup(info, "accumulate_ordering");
    if (val && strcmp(val, "none") == 0) {
        /* For MPI-3, "none" means no ordering and is not default. */
        MPIDIG_WIN(win, info_args).accumulate_ordering = 0;
    } else if (val) {
        int save_ordering = MPIDIG_WIN(win, info_args).accumulate_ordering;
        MPIDIG_WIN(win, info_args).accumulate_ordering = 0;

        char *value, *token, *savePtr = NULL;
        value = MPL_strdup(val);
        token = (char *) strtok_r(value, ",", &savePtr);

        while (token) {
            if (!memcmp(token, "rar", 3))
                MPIDIG_WIN(win, info_args).accumulate_ordering =
                    (MPIDIG_WIN(win, info_args).accumulate_ordering | MPIDIG_ACCU_ORDER_RAR);
            else if (!memcmp(token, "raw", 3))
                MPIDIG_WIN(win, info_args).accumulate_ordering =
                    (MPIDIG_WIN(win, info_args).accumulate_ordering | MPIDIG_ACCU_ORDER_RAW);
            else if (!memcmp(token, "war", 3))
                MPIDIG_WIN(win, info_args).accumulate_ordering =
                    (MPIDIG_WIN(win, info_args).accumulate_ordering | MPIDIG_ACCU_ORDER_WAR);
            else if (!memcmp(token, "waw", 3))
                MPIDIG_WIN(win, info_args).accumulate_ordering =
                    (MPIDIG_WIN(win, info_args).accumulate_ordering | MPIDIG_ACCU_ORDER_WAW);
            else
                MPIR_ERR_SETANDSTMT(mpi_errno, MPI_ERR_ARG, goto fn_fail, "**info");

            token = (char *) strtok_r(NULL, ",", &savePtr);
        }

        if (MPIDIG_WIN(win, info_args).accumulate_ordering == 0)
            MPIDIG_WIN(win, info_args).accumulate_ordering = save_ordering;

        MPL_free(value);
    }

    val = MPIR_Info_lookup(info, "accumulate_ops");
    if (val) {
        if (!strcmp(val, "same_op"))
            MPIDIG_WIN(win, info_args).accumulate_ops = MPIDIG_ACCU_SAME_OP;
        else if (!strcmp(val, "same_op_no_op"))
            MPIDIG_WIN(win, info_args).accumulate_ops = MPIDIG_ACCU_SAME_OP_NO_OP;
    }

    INFO_GET_BOOL(info, "same_disp_unit", MPIDIG_WIN(win, info_args).same_disp_unit);
    INFO_GET_BOOL(info, "same_size", MPIDIG_WIN(win, info_args).same_size);
    INFO_GET_BOOL(info, "symheap_required", MPIDIG_WIN(win, info_args).symheap_required);
    if (MPIDIG_WIN(win, info_args).symheap_required) {
        /* symheap requires alloc_shared_noncontig */
        MPIDIG_WIN(win, info_args).alloc_shared_noncontig = 1;
    }
    INFO_GET_BOOL(info, "alloc_shared_noncontig",
                  MPIDIG_WIN(win, info_args).alloc_shared_noncontig);
    INFO_GET_BOOL(info, "alloc_shm", MPIDIG_WIN(win, info_args).alloc_shm);
    INFO_GET_BOOL(info, "optimized_mr", MPIDIG_WIN(win, info_args).optimized_mr);

    /* We allow the user to set the following atomics hint only at window init time,
     * all future updates by win_set_info are ignored. This is because we do not
     * have a good way to ensure all outstanding atomic ops have been completed
     * on all processes especially in passive-target epochs. */
    val = MPIR_Info_lookup(info, "which_accumulate_ops");
    if (val) {
        parse_info_accu_ops_str(val, &MPIDIG_WIN(win, info_args).which_accumulate_ops);
    }

    INFO_GET_BOOL(info, "accumulate_noncontig_dtype",
                  MPIDIG_WIN(win, info_args).accumulate_noncontig_dtype);

    val = MPIR_Info_lookup(info, "accumulate_max_bytes");
    if (val) {
        if (!strcmp(val, "unlimited") || !strcmp(val, "-1"))
            MPIDIG_WIN(win, info_args).accumulate_max_bytes = -1;
        else {
            long max_bytes = atol(val);
            if (max_bytes >= 0)
                MPIDIG_WIN(win, info_args).accumulate_max_bytes = max_bytes;
        }
    }

    INFO_GET_BOOL(info, "disable_shm_accumulate",
                  MPIDIG_WIN(win, info_args).disable_shm_accumulate);
    INFO_GET_BOOL(info, "coll_attach", MPIDIG_WIN(win, info_args).coll_attach);

    val = MPIR_Info_lookup(info, "perf_preference");
    if (val) {
        parse_info_perf_preference_str(val, &MPIDIG_WIN(win, info_args).perf_preference);
    }

    val = MPIR_Info_lookup(info, "mpi_accumulate_granularity");
    if (val) {
        int value = atoi(val);
        if (value > 0) {
            MPIDIG_WIN(win, info_args).accumulate_granularity = value;
        } else {
            MPIDIG_WIN(win, info_args).accumulate_granularity = 0;
        }
    }

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

static int win_init(MPI_Aint length, int disp_unit, MPIR_Win ** win_ptr, MPIR_Info * info,
                    MPIR_Comm * comm_ptr, int create_flavor, int model)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_Win *win = (MPIR_Win *) MPIR_Handle_obj_alloc(&MPIR_Win_mem);
    MPIDIG_win_target_t *targets = NULL;
    MPIR_Comm *win_comm_ptr;

    MPIR_FUNC_ENTER;

    MPIR_ERR_CHKANDSTMT(win == NULL, mpi_errno, MPI_ERR_NO_MEM, goto fn_fail, "**nomem");
    *win_ptr = win;

    memset(&win->dev.am, 0, sizeof(MPIDIG_win_t));

    MPIR_Info *tmp_info;
    mpi_errno = MPIR_Info_alloc(&tmp_info);
    MPIR_ERR_CHECK(mpi_errno);
    mpi_errno = MPIR_Info_push(tmp_info, "inherit_vci", "true");
    MPIR_ERR_CHECK(mpi_errno);

    /* Duplicate the original communicator here to avoid having collisions
     * between internal collectives */
    mpi_errno = MPIR_Comm_dup_with_info_impl(comm_ptr, tmp_info, &win_comm_ptr);
    MPIR_ERR_CHECK(mpi_errno);

    mpi_errno = MPIR_Info_free_impl(tmp_info);
    MPIR_ERR_CHECK(mpi_errno);

    MPIDIG_WIN(win, targets) = targets;

    {
        int thr_err;
        MPID_Thread_mutex_create(&win->mutex, &thr_err);
        MPIR_Assert(thr_err == 0);
    }

    win->errhandler = NULL;
    win->base = NULL;
    win->size = length;
    win->disp_unit = disp_unit;
    win->create_flavor = create_flavor;
    win->model = model;
    win->copyCreateFlavor = 0;
    win->copyModel = 0;
    win->attributes = NULL;
    win->comm_ptr = win_comm_ptr;
    win->copyDispUnit = 0;
    win->copySize = 0;
    MPIDIG_WIN(win, shared_table) = NULL;
    MPIDIG_WIN(win, sync).assert_mode = 0;

    /* Initialize the info (hint) flags per window */
    MPIDIG_WIN(win, info_args).no_locks = 0;
    MPIDIG_WIN(win, info_args).accumulate_ordering = (MPIDIG_ACCU_ORDER_RAR |
                                                      MPIDIG_ACCU_ORDER_RAW |
                                                      MPIDIG_ACCU_ORDER_WAR |
                                                      MPIDIG_ACCU_ORDER_WAW);
    MPIDIG_WIN(win, info_args).accumulate_ops = MPIDIG_ACCU_SAME_OP_NO_OP;
    MPIDIG_WIN(win, info_args).same_size = 0;
    MPIDIG_WIN(win, info_args).same_disp_unit = 0;
    MPIDIG_WIN(win, info_args).alloc_shared_noncontig = 0;
    if (win->create_flavor == MPI_WIN_FLAVOR_ALLOCATE
        || win->create_flavor == MPI_WIN_FLAVOR_SHARED) {
        MPIDIG_WIN(win, info_args).alloc_shm = 1;
    } else {
        MPIDIG_WIN(win, info_args).alloc_shm = 0;
    }

    /* default any op */
    int op_index;
    MPIDIG_WIN(win, info_args).which_accumulate_ops = 0;
    for (op_index = 0; op_index < MPIDIG_ACCU_NUM_OP; op_index++)
        MPIDIG_WIN(win, info_args).which_accumulate_ops |= (1 << op_index);
    MPIDIG_WIN(win, info_args).accumulate_noncontig_dtype = true;
    MPIDIG_WIN(win, info_args).accumulate_max_bytes = -1;
    MPIDIG_WIN(win, info_args).disable_shm_accumulate = false;
    MPIDIG_WIN(win, info_args).coll_attach = false;
    MPIDIG_WIN(win, info_args).optimized_mr = false;
    MPIDIG_WIN(win, info_args).accumulate_granularity = 0;
    MPIDIG_WIN(win, info_args).symheap_required = 0;

    if ((info != NULL) && ((int *) info != (int *) MPI_INFO_NULL)) {
        mpi_errno = win_set_info(win, info, TRUE /* is_init */);
        MPIR_ERR_CHECK(mpi_errno);
    }


    MPIDIG_WIN(win, mmap_sz) = 0;
    MPIDIG_WIN(win, mmap_addr) = NULL;

    MPIR_cc_set(&MPIDIG_WIN(win, local_cmpl_cnts), 0);
    MPIR_cc_set(&MPIDIG_WIN(win, am_inflight_cnts), 0);
    MPIR_cc_set(&MPIDIG_WIN(win, am_done_total), 0);
    MPIR_cc_set(&MPIDIG_WIN(win, remote_cmpl_cnts), 0);
    MPIR_cc_set(&MPIDIG_WIN(win, remote_acc_cmpl_cnts), 0);

    MPIDIG_WIN(win, win_id) = MPIDIG_generate_win_id(comm_ptr);
    MPIDIU_map_set(MPIDI_global.win_map, MPIDIG_WIN(win, win_id), win, MPL_MEM_RMA);

    if (comm_ptr->stream_comm_type == MPIR_STREAM_COMM_NONE) {
        MPIDI_WIN(win, am_vci) = MPIDI_get_vci(SRC_VCI_FROM_SENDER, win->comm_ptr, 0, 0, 0);
        MPIDI_WIN(win, vci_table) = NULL;
    } else if (comm_ptr->stream_comm_type == MPIR_STREAM_COMM_SINGLE) {
        int *vci_table = MPL_malloc(comm_ptr->local_size * sizeof(int), MPL_MEM_OTHER);
        for (int i = 0; i < comm_ptr->local_size; i++) {
            vci_table[i] = comm_ptr->stream_comm.single.vci_table[i];
        }
        MPIDI_WIN(win, am_vci) = vci_table[comm_ptr->rank];
        MPIDI_WIN(win, vci_table) = vci_table;
    } else if (comm_ptr->stream_comm_type == MPIR_STREAM_COMM_MULTIPLEX) {
        int *vci_table = MPL_malloc(comm_ptr->local_size * sizeof(int), MPL_MEM_OTHER);
        for (int i = 0; i < comm_ptr->local_size; i++) {
            int displ = comm_ptr->stream_comm.multiplex.vci_displs[i];
            vci_table[i] = comm_ptr->stream_comm.multiplex.vci_table[displ];
        }
        MPIDI_WIN(win, am_vci) = vci_table[comm_ptr->rank];
        MPIDI_WIN(win, vci_table) = vci_table;
    } else {
        MPIR_Assert(0);
    }

    /* set winattr for performance optimization at fast path:
     * - check if comm is COMM_WORLD or dup of COMM_WORLD
     * - check if disable_shm_accumulate hint is set
     * - check if SAME_OP_NO_OP is set for accumulates */
    MPIDI_WIN(win, winattr) = 0;

    if (MPIR_Process.comm_world) {
        int comm_compare_result = MPI_UNEQUAL;
        mpi_errno = MPIR_Comm_compare_impl(comm_ptr, MPIR_Process.comm_world, &comm_compare_result);
        MPIR_ERR_CHECK(mpi_errno);

        if (comm_compare_result == MPI_CONGRUENT || comm_compare_result == MPI_IDENT)
            MPIDI_WIN(win, winattr) |= MPIDI_WINATTR_DIRECT_INTRA_COMM;
    }

    update_winattr_after_set_info(win);

    /* If no local processes on each node, set ACCU_NO_SHM to enable native atomics */
    bool no_local = false, all_no_local = false;
    if (!comm_ptr->node_comm)
        no_local = true;

    mpi_errno = MPIR_Allreduce_fallback(&no_local, &all_no_local, 1, MPIR_C_BOOL_INTERNAL,
                                        MPI_LAND, comm_ptr, MPIR_COLL_ATTR_SYNC);
    MPIR_ERR_CHECK(mpi_errno);
    if (all_no_local)
        MPIDI_WIN(win, winattr) |= MPIDI_WINATTR_ACCU_NO_SHM;

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

static int win_finalize(MPIR_Win ** win_ptr)
{
    int mpi_errno = MPI_SUCCESS;
    int all_completed = 0;
    MPIR_Win *win = *win_ptr;
    MPIR_FUNC_ENTER;

    /* All local outstanding OPs should have been completed. */
    MPIR_Assert(MPIR_cc_get(MPIDIG_WIN(win, local_cmpl_cnts)) == 0);
    MPIR_Assert(MPIR_cc_get(MPIDIG_WIN(win, remote_cmpl_cnts)) == 0);
    MPIR_Assert(MPIR_cc_get(MPIDIG_WIN(win, remote_acc_cmpl_cnts)) == 0);

    /* Make progress till all OPs have been completed */
    do {
        bool all_local_completed, all_remote_completed;

        /* NOTE: MPID_Win_free does not take on locks */
        mpi_errno = MPID_Progress_test(NULL);
        MPIR_ERR_CHECK(mpi_errno);

        all_local_completed = MPIDIG_win_check_all_targets_local_completed(win);
        all_remote_completed = MPIDIG_win_check_all_targets_remote_completed(win);

        /* Local completion counter might be updated later than remote completion
         * (at request completion), so we need to check it before release entire
         * window. */
        all_completed = (MPIR_cc_get(MPIDIG_WIN(win, local_cmpl_cnts)) == 0) &&
            (MPIR_cc_get(MPIDIG_WIN(win, remote_cmpl_cnts)) == 0) &&
            (MPIR_cc_get(MPIDIG_WIN(win, remote_acc_cmpl_cnts)) == 0) &&
            all_local_completed && all_remote_completed;
    } while (all_completed != 1);

    MPL_free(MPIDI_WIN(win, vci_table));

    mpi_errno = MPIDI_NM_mpi_win_free_hook(win);
    MPIR_ERR_CHECK(mpi_errno);

#ifndef MPIDI_CH4_DIRECT_NETMOD
    mpi_errno = MPIDI_SHM_mpi_win_free_hook(win);
    MPIR_ERR_CHECK(mpi_errno);
#endif

    MPIDIG_win_target_cleanall(win);
    MPIDIG_win_hash_clear(win);

    if (win->create_flavor == MPI_WIN_FLAVOR_ALLOCATE ||
        win->create_flavor == MPI_WIN_FLAVOR_SHARED) {
        /* if more than one process on a node, we use shared memory by default */
        if (MPIDIG_WIN(win, mmap_addr)) {
            mpi_errno = MPIDU_shm_free(MPIDIG_WIN(win, mmap_addr));
            MPIR_ERR_CHECK(mpi_errno);

            /* if shared memory allocation fails or zero size window, free the table at allocation. */
            MPL_free(MPIDIG_WIN(win, shared_table));
        } else
            MPL_free(win->base);
    }

    MPIDIU_map_erase(MPIDI_global.win_map, MPIDIG_WIN(win, win_id));

    MPIR_Comm_release(win->comm_ptr);
    {
        int thr_err;
        MPID_Thread_mutex_destroy(&win->mutex, &thr_err);
        MPIR_Assert(thr_err == 0);
    }
    MPIR_Handle_obj_free(&MPIR_Win_mem, win);

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

/* Allocate RMA window over shared memory region. Used by both win_allocate
 * and win_allocate_shared.
 *
 * This routine allocates window memory region on each node from shared
 * memory, and initializes the shared_table structure that stores each
 * node process's size, disp_unit, and start address for shm RMA operations
 * and query routine.*/

static int need_symmheap(MPIR_Win * win, MPIR_Comm * comm_ptr, MPI_Aint size, bool has_local,
                         bool * flag_out);
static int init_shared_table(MPIR_Win * win, MPIR_Comm * shm_comm_ptr,
                             MPI_Aint size, int disp_unit);
static void update_shared_table(MPIR_Win * win, int local_size, int local_rank, void **base_ptr);

static int win_shm_alloc_impl(MPI_Aint size, int disp_unit, MPIR_Comm * comm_ptr, void **base_ptr,
                              MPIR_Win ** win_ptr, int shm_option)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_Win *win = *win_ptr;

    MPIR_CHKPMEM_DECL();
    MPIR_FUNC_ENTER;

    bool shm_mapped = false;

    MPIR_Comm *shm_comm_ptr = comm_ptr->node_comm;
    bool has_local = (shm_comm_ptr && shm_comm_ptr->local_size > 1);

    /* Should we try symmetric heap? */
    bool global_symheap_flag;
    mpi_errno = need_symmheap(win, comm_ptr, size, has_local, &global_symheap_flag);
    MPIR_ERR_CHECK(mpi_errno);

    /* initialize shared_table and get total size on a node for shared memory allocation. */
    if (has_local) {
        mpi_errno = init_shared_table(win, shm_comm_ptr, size, disp_unit);
        MPIR_ERR_CHECK(mpi_errno);

        /* if all processes give zero size on a single node window, simply return. */
        if (MPIDIG_WIN(win, mmap_sz) == 0 && shm_comm_ptr->local_size == comm_ptr->local_size) {
            *base_ptr = NULL;
            goto fn_exit;
        }
    } else {
        MPIDIG_WIN(win, mmap_sz) = size;
    }

    /* first try global symmetric heap segment allocation */
    if (global_symheap_flag) {
        MPI_Aint my_offset = 0;
        MPIDIG_win_shared_info_t *shared_table = MPIDIG_WIN(win, shared_table);
        for (int i = 0; i < shm_comm_ptr->rank; i++) {
            if (MPIDIG_WIN(win, info_args).alloc_shared_noncontig) {
                my_offset += MPIDU_shm_get_mapsize(shared_table[i].size, NULL);
            } else {
                my_offset += shared_table[i].size;
            }
        }

        int rc = MPIDU_shm_alloc_symm_all(comm_ptr, MPIDIG_WIN(win, mmap_sz), my_offset,
                                          &MPIDIG_WIN(win, mmap_addr));
        if (rc == MPI_SUCCESS) {
            shm_mapped = true;
        } else {
            /* if symheap_required, then we need fail here */
            mpi_errno = rc;
            goto fn_fail;
        }
    }

    if (!shm_mapped) {
        /* if this node has zero size, we are done. */
        if (MPIDIG_WIN(win, mmap_sz) == 0) {
            *base_ptr = NULL;
            goto fn_exit;
        }
        /* single process do not need shared memory, just malloc */
        if (!has_local) {
            MPIR_CHKPMEM_MALLOC(*base_ptr, size, MPL_MEM_SHM);
            MPL_VG_MEM_INIT(*base_ptr, size);
            goto fn_exit;
        }

        /* normal shm segment allocation */
        int rc = MPIDU_shm_alloc(shm_comm_ptr, MPIDIG_WIN(win, mmap_sz),
                                 &MPIDIG_WIN(win, mmap_addr));
        if (rc == MPI_SUCCESS) {
            shm_mapped = true;
        }
    }

    if (shm_mapped) {
        if (has_local) {
            update_shared_table(win, shm_comm_ptr->local_size, shm_comm_ptr->rank, base_ptr);
        }
        goto fn_exit;
    }

    /* still no shm */
    if (shm_option == SHM_WIN_REQUIRED) {
        /* throw error here if shm allocation is required but fails */
        MPIR_ERR_SETANDJUMP(mpi_errno, MPI_ERR_OTHER, "**alloc_shar_mem");
    } else {
        /* just malloc at this point */
        MPIR_CHKPMEM_MALLOC(*base_ptr, size, MPL_MEM_SHM);
        MPL_VG_MEM_INIT(*base_ptr, size);
        goto fn_exit;
    }

  fn_exit:
    /* free shared_table if no shm segment allocated */
    if (has_local && !shm_mapped) {
        MPL_free(MPIDIG_WIN(win, shared_table));
        MPIDIG_WIN(win, shared_table) = NULL;
    }
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    MPIR_CHKPMEM_REAP();
    goto fn_exit;
}

/* global symm heap can be successful only when any of the following conditions meet.
 * Thus, we can skip unnecessary global symm heap retry based on condition check.
 * - no shared memory node (i.e., single process per node)
 * - size of each process on the shared memory node is page aligned,
 *   thus all process can be assigned to a page aligned start address.
 * - user sets alloc_shared_noncontig=true, thus we can internally make
 *   the size aligned on each process.
 */
static int need_symmheap(MPIR_Win * win, MPIR_Comm * comm_ptr, MPI_Aint size, bool has_local,
                         bool * flag_out)
{
    int mpi_errno = MPI_SUCCESS;

    if (!MPIDIG_WIN(win, info_args).symheap_required) {
        *flag_out = false;
        goto fn_exit;
    }

    /* single process can't tell symmheap anyway */
    if (comm_ptr->local_size == 1) {
        *flag_out = false;
        goto fn_fail;
    }

    bool symheap_flag;
    /* if my size is not page aligned and noncontig is disabled, skip global symheap. */
    if (size != MPIDU_shm_get_mapsize(size, NULL) &&
        !MPIDIG_WIN(win, info_args).alloc_shared_noncontig) {
        symheap_flag = false;
    } else {
        symheap_flag = true;
    }
    mpi_errno = MPIR_Allreduce_fallback(&symheap_flag, flag_out, 1, MPIR_C_BOOL_INTERNAL,
                                        MPI_LAND, comm_ptr, MPIR_COLL_ATTR_SYNC);
    MPIR_ERR_CHECK(mpi_errno);

    if (!(*flag_out)) {
        MPIR_ERR_SETANDJUMP(mpi_errno, MPI_ERR_OTHER, "**winsymheap");
    }

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

static int init_shared_table(MPIR_Win * win, MPIR_Comm * shm_comm_ptr, MPI_Aint size, int disp_unit)
{
    int mpi_errno = MPI_SUCCESS;

    MPIDIG_win_shared_info_t *shared_table;
    shared_table = MPL_malloc(sizeof(MPIDIG_win_shared_info_t) * shm_comm_ptr->local_size,
                              MPL_MEM_SHM);
    MPIR_ERR_CHKANDJUMP(!shared_table, mpi_errno, MPI_ERR_OTHER, "**nomem");

    shared_table[shm_comm_ptr->rank].size = size;
    shared_table[shm_comm_ptr->rank].disp_unit = disp_unit;
    shared_table[shm_comm_ptr->rank].shm_base_addr = NULL;

    MPIR_T_PVAR_TIMER_START(RMA, rma_wincreate_allgather);
    mpi_errno = MPIR_Allgather_fallback(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, shared_table,
                                        sizeof(MPIDIG_win_shared_info_t), MPIR_BYTE_INTERNAL,
                                        shm_comm_ptr, MPIR_COLL_ATTR_SYNC);
    MPIR_T_PVAR_TIMER_END(RMA, rma_wincreate_allgather);
    MPIR_ERR_CHECK(mpi_errno);

    MPI_Aint total_shm_size = 0;
    for (int i = 0; i < shm_comm_ptr->local_size; i++) {
        if (MPIDIG_WIN(win, info_args).alloc_shared_noncontig) {
            total_shm_size += MPIDU_shm_get_mapsize(shared_table[i].size, NULL);
        } else {
            total_shm_size += shared_table[i].size;
        }
    }

    /* because MPI_shm follows a create & attach mode, we need to set the
     * size of entire shared memory segment on each node as the size of
     * each process. */
    MPIDIG_WIN(win, mmap_sz) = MPIDU_shm_get_mapsize(total_shm_size, NULL);
    MPIDIG_WIN(win, shared_table) = shared_table;

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

static void update_shared_table(MPIR_Win * win, int local_size, int local_rank, void **base_ptr)
{
    MPIDIG_win_shared_info_t *shared_table = MPIDIG_WIN(win, shared_table);
    char *cur_base = (char *) MPIDIG_WIN(win, mmap_addr);
    for (int i = 0; i < local_size; i++) {
        if (shared_table[i].size) {
            shared_table[i].shm_base_addr = cur_base;
        } else {
            shared_table[i].shm_base_addr = NULL;
        }

        if (MPIDIG_WIN(win, info_args).alloc_shared_noncontig) {
            cur_base += MPIDU_shm_get_mapsize(shared_table[i].size, NULL);
        } else {
            cur_base += shared_table[i].size;
        }
    }
    *base_ptr = shared_table[local_rank].shm_base_addr;
}

int MPIDIG_RMA_Init_sync_pvars(void)
{
    int mpi_errno = MPI_SUCCESS;
    /* rma_winlock_getlocallock */
    MPIR_T_PVAR_TIMER_REGISTER_STATIC(RMA,
                                      MPI_DOUBLE,
                                      rma_winlock_getlocallock,
                                      MPI_T_VERBOSITY_MPIDEV_DETAIL,
                                      MPI_T_BIND_NO_OBJECT,
                                      MPIR_T_PVAR_FLAG_READONLY,
                                      "RMA", "WIN_LOCK:Get local lock (in seconds)");

    /* rma_wincreate_allgather */
    MPIR_T_PVAR_TIMER_REGISTER_STATIC(RMA,
                                      MPI_DOUBLE,
                                      rma_wincreate_allgather,
                                      MPI_T_VERBOSITY_MPIDEV_DETAIL,
                                      MPI_T_BIND_NO_OBJECT,
                                      MPIR_T_PVAR_FLAG_READONLY,
                                      "RMA", "WIN_CREATE:Allgather (in seconds)");

    /* rma_amhdr_set */
    MPIR_T_PVAR_TIMER_REGISTER_STATIC(RMA,
                                      MPI_DOUBLE,
                                      rma_amhdr_set,
                                      MPI_T_VERBOSITY_MPIDEV_DETAIL,
                                      MPI_T_BIND_NO_OBJECT,
                                      MPIR_T_PVAR_FLAG_READONLY,
                                      "RMA", "Set fields in AM Handler (in seconds)");

    return mpi_errno;
}

int MPIDIG_mpi_win_set_info(MPIR_Win * win, MPIR_Info * info)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_FUNC_ENTER;

    mpi_errno = win_set_info(win, info, FALSE /* is_init */);
    MPIR_ERR_CHECK(mpi_errno);

    /* Do not update winattr except for info set at window creation.
     * Because it will change RMA's behavior which requires collective synchronization. */

    mpi_errno = MPIR_Barrier_fallback(win->comm_ptr, MPIR_COLL_ATTR_SYNC);
  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

int MPIDIG_mpi_win_get_info(MPIR_Win * win, MPIR_Info ** info_p_p)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_FUNC_ENTER;

    mpi_errno = MPIR_Info_alloc(info_p_p);
    if (MPI_SUCCESS != mpi_errno) {
        *info_p_p = NULL;
        MPIR_ERR_POP(mpi_errno);
    }

    if (MPIDIG_WIN(win, info_args).no_locks)
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "no_locks", "true");
    else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "no_locks", "false");

    MPIR_ERR_CHECK(mpi_errno);

    {
#define BUFSIZE 32
        char buf[BUFSIZE];
        int c = 0;

        MPL_COMPILE_TIME_ASSERT(BUFSIZE >= 16); /* maximum: strlen("rar,raw,war,waw") + 1 */

        if (MPIDIG_WIN(win, info_args).accumulate_ordering & MPIDIG_ACCU_ORDER_RAR)
            c += snprintf(buf, BUFSIZE, "rar");

        if (MPIDIG_WIN(win, info_args).accumulate_ordering & MPIDIG_ACCU_ORDER_RAW)
            c += snprintf(buf + c, BUFSIZE - c, "%sraw", (c > 0) ? "," : "");

        if (MPIDIG_WIN(win, info_args).accumulate_ordering & MPIDIG_ACCU_ORDER_WAR)
            c += snprintf(buf + c, BUFSIZE - c, "%swar", (c > 0) ? "," : "");

        if (MPIDIG_WIN(win, info_args).accumulate_ordering & MPIDIG_ACCU_ORDER_WAW)
            c += snprintf(buf + c, BUFSIZE - c, "%swaw", (c > 0) ? "," : "");

        if (c == 0) {
            strncpy(buf, "none", BUFSIZE);
        }

        mpi_errno = MPIR_Info_set_impl(*info_p_p, "accumulate_ordering", buf);
        MPIR_ERR_CHECK(mpi_errno);
#undef BUFSIZE
    }

    if (MPIDIG_WIN(win, info_args).accumulate_ops == MPIDIG_ACCU_SAME_OP)
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "accumulate_ops", "same_op");
    else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "accumulate_ops", "same_op_no_op");

    MPIR_ERR_CHECK(mpi_errno);

    if (MPIDIG_WIN(win, info_args).alloc_shared_noncontig)
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "alloc_shared_noncontig", "true");
    else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "alloc_shared_noncontig", "false");

    MPIR_ERR_CHECK(mpi_errno);

    if (MPIDIG_WIN(win, info_args).same_size)
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "same_size", "true");
    else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "same_size", "false");

    MPIR_ERR_CHECK(mpi_errno);

    if (MPIDIG_WIN(win, info_args).same_disp_unit)
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "same_disp_unit", "true");
    else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "same_disp_unit", "false");

    MPIR_ERR_CHECK(mpi_errno);

    if (MPIDIG_WIN(win, info_args).alloc_shm)
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "alloc_shm", "true");
    else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "alloc_shm", "false");

    MPIR_ERR_CHECK(mpi_errno);

    {   /* Keep buf as a local variable for which_accumulate_ops key. */
        char buf[128];
        get_info_accu_ops_str(MPIDIG_WIN(win, info_args).which_accumulate_ops, &buf[0],
                              sizeof(buf));
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "which_accumulate_ops", buf);
        MPIR_ERR_CHECK(mpi_errno);
    }

    if (MPIDIG_WIN(win, info_args).accumulate_noncontig_dtype)
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "accumulate_noncontig_dtype", "true");
    else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "accumulate_noncontig_dtype", "false");
    MPIR_ERR_CHECK(mpi_errno);

    if (MPIDIG_WIN(win, info_args).accumulate_max_bytes >= 0) {
        char buf[32];           /* make sure 64-bit integer can fit */
        snprintf(buf, sizeof(buf), "%ld", (long) MPIDIG_WIN(win, info_args).accumulate_max_bytes);
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "accumulate_max_bytes", buf);
    } else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "accumulate_max_bytes", "unlimited");
    MPIR_ERR_CHECK(mpi_errno);

    if (MPIDIG_WIN(win, info_args).disable_shm_accumulate)
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "disable_shm_accumulate", "true");
    else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "disable_shm_accumulate", "false");
    MPIR_ERR_CHECK(mpi_errno);

    if (MPIDIG_WIN(win, info_args).coll_attach)
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "coll_attach", "true");
    else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "coll_attach", "false");
    MPIR_ERR_CHECK(mpi_errno);

    {   /* Keep buf as a local variable for perf_preference key. */
        char buf[128];
        get_info_perf_preference_str(MPIDIG_WIN(win, info_args).perf_preference, &buf[0],
                                     sizeof(buf));
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "perf_preference", buf);
        MPIR_ERR_CHECK(mpi_errno);
    }

    if (MPIDIG_WIN(win, info_args).optimized_mr) {
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "optimized_mr", "true");
    } else {
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "optimized_mr", "false");
    }
    MPIR_ERR_CHECK(mpi_errno);

    if (MPIDIG_WIN(win, info_args).symheap_required)
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "symheap_required", "true");
    else
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "symheap_required", "false");

    MPIR_ERR_CHECK(mpi_errno);

    if (win->comm_ptr) {
        char *memory_alloc_kinds;
        MPIR_get_memory_kinds_from_comm(win->comm_ptr, &memory_alloc_kinds);
        mpi_errno = MPIR_Info_set_impl(*info_p_p, "mpi_memory_alloc_kinds", memory_alloc_kinds);
        MPIR_ERR_CHECK(mpi_errno);
    }

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    if (*info_p_p != NULL) {
        MPIR_Info_free_impl(*info_p_p);
        *info_p_p = NULL;
    }
    goto fn_exit;
}

/* TEST-ONLY fence timing trace. Env MPIR_FENCE_TRACE=<prefix>: the first window (comm size > 1)
 * created records, for every fence, the local time of fence entry (drain starts), barrier entry
 * (drain done) and barrier exit. Rank clocks are aligned to rank 0 by ping-pong (min round trip of
 * 8) at the first fence and again at window free, interpolating linearly in between. At window
 * free rank 0 writes <prefix>.raw (rank fence t_enter t_barrier_in t_barrier_out, seconds since
 * the first fence's last barrier exit, rank 0 clock) and <prefix>.summary (per fence: first/last
 * drain start, first/last barrier entry, first/last barrier exit, with ranks). */
#include <time.h>
#define FTR_MAX 8192
#define FTR_NV 8         /* t_enter t_bin t_bout n_get t_get_sum t_get_max t_first_get t_last_get */
int MPIDIG_ftr_on;
int MPIDIG_ftr_path;
double MPIDIG_ftr_prog_us;
extern long MPIR_T_blocking_copy_n;
extern double MPIR_T_blocking_copy_us;
static struct {
    double n, sum, max, first, last;    /* gets since the last fence exit */
} ftr_g;
/* per path-bit combination (64) x size class (<16K, <64K, >=64K): n, us, prog_us, bcopy_us,
 * bcopy_n, max_us; plus a log2(us) histogram of call times per combination */
#define FTR_NP 64
#define FTR_NS 3
#define FTR_NQ 6
#define FTR_NH 20
static double ftr_ps[FTR_NP][FTR_NS][FTR_NQ];
static double ftr_ph[FTR_NP][FTR_NH];
static double ftr_g_prog0, ftr_g_bc0;
static long ftr_g_bcn0;
/* SHM get segments (MR_PREFERRED GPU path): per segment sum, max, slow calls it dominated; then
 * n_calls, n_slow (> 1 ms), slow_us, slow calls with event pool growth, with cmdlist creation,
 * event pool us inside slow calls, cmdlist us inside slow calls, event pools in all calls,
 * event pool us in all calls */
#define FTR_SHM_NV (FTR_SHM_NSEG * 3 + 9)
static double ftr_shm[FTR_SHM_NV];
extern double MPL_T_evpool_us, MPL_T_cmdl_us;
extern long MPL_T_evpool_n, MPL_T_cmdl_n;
static double shm_ep_us0, shm_cl_us0;
static long shm_ep_n0, shm_cl_n0;
static struct {
    int init, on, nf;
    MPIR_Win *win;
    char prefix[512];
    double (*t)[FTR_NV];
    double *off0, *off1, *ts0, *ts1;    /* rank 0: per-rank offset and rank-0 time of each sync */
} ftr;

static double ftr_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* rank 0 learns off[r] = clock_r - clock_0 at rank-0 time ts[r] */
static void ftr_sync(MPIR_Comm * comm, double *off, double *ts)
{
    int n = comm->local_size, me = comm->rank;
    double v;
    if (me == 0) {
        off[0] = 0;
        ts[0] = ftr_now();
        for (int r = 1; r < n; r++) {
            double best = 1e30;
            for (int k = 0; k < 8; k++) {
                double t1 = ftr_now();
                MPIC_Send(&t1, sizeof(double), MPIR_BYTE_INTERNAL, r, MPIR_BARRIER_TAG, comm, MPIR_COLL_ATTR_SYNC);
                MPIC_Recv(&v, sizeof(double), MPIR_BYTE_INTERNAL, r, MPIR_BARRIER_TAG, comm, MPI_STATUS_IGNORE);
                double t2 = ftr_now();
                if (t2 - t1 < best) {
                    best = t2 - t1;
                    off[r] = v - (t1 + t2) / 2;
                    ts[r] = (t1 + t2) / 2;
                }
            }
        }
    } else {
        for (int k = 0; k < 8; k++) {
            MPIC_Recv(&v, sizeof(double), MPIR_BYTE_INTERNAL, 0, MPIR_BARRIER_TAG, comm, MPI_STATUS_IGNORE);
            v = ftr_now();
            MPIC_Send(&v, sizeof(double), MPIR_BYTE_INTERNAL, 0, MPIR_BARRIER_TAG, comm, MPIR_COLL_ATTR_SYNC);
        }
    }
}

double MPIDIG_ftr_time(void)
{
    return ftr_now();
}

void MPIDIG_ftr_shm_begin(void)
{
    shm_ep_us0 = MPL_T_evpool_us;
    shm_ep_n0 = MPL_T_evpool_n;
    shm_cl_us0 = MPL_T_cmdl_us;
    shm_cl_n0 = MPL_T_cmdl_n;
}

void MPIDIG_ftr_shm_end(const double *t, int nt)
{
    double *b = ftr_shm + FTR_SHM_NSEG * 3;
    double tot = t[nt - 1] - t[0];
    int dom = -1;
    double dmax = -1;
    for (int k = 0; k + 1 < nt && k < FTR_SHM_NSEG; k++) {
        double d = t[k + 1] - t[k];
        ftr_shm[k * 3] += d;
        if (d > ftr_shm[k * 3 + 1])
            ftr_shm[k * 3 + 1] = d;
        if (d > dmax) {
            dmax = d;
            dom = k;
        }
    }
    long dep = MPL_T_evpool_n - shm_ep_n0, dcl = MPL_T_cmdl_n - shm_cl_n0;
    b[0] += 1;
    b[7] += dep;
    b[8] += MPL_T_evpool_us - shm_ep_us0;
    if (tot > 1000) {
        b[1] += 1;
        b[2] += tot;
        if (dom >= 0)
            ftr_shm[dom * 3 + 2] += 1;
        if (dep)
            b[3] += 1;
        if (dcl)
            b[4] += 1;
        b[5] += MPL_T_evpool_us - shm_ep_us0;
        b[6] += MPL_T_cmdl_us - shm_cl_us0;
    }
}

void MPIDIG_ftr_get_end2(double t0, MPI_Aint bytes)
{
    double t = ftr_now(), d = t - t0;
    int p = MPIDIG_ftr_path & (FTR_NP - 1);
    int sc = bytes < 16384 ? 0 : bytes < 65536 ? 1 : 2;
    double *q = ftr_ps[p][sc];
    q[0] += 1;
    q[1] += d;
    q[2] += MPIDIG_ftr_prog_us - ftr_g_prog0;
    q[3] += MPIR_T_blocking_copy_us - ftr_g_bc0;
    q[4] += MPIR_T_blocking_copy_n - ftr_g_bcn0;
    if (d > q[5])
        q[5] = d;
    int h = 0;
    while (h < FTR_NH - 1 && d >= (double) (1 << h))
        h++;
    ftr_ph[p][h] += 1;
    MPIDIG_ftr_get_end(t0);
}

double MPIDIG_ftr_get_begin(void)
{
    double t = ftr_now();
    MPIDIG_ftr_path = 0;
    ftr_g_prog0 = MPIDIG_ftr_prog_us;
    ftr_g_bc0 = MPIR_T_blocking_copy_us;
    ftr_g_bcn0 = MPIR_T_blocking_copy_n;
    if (ftr_g.n == 0)
        ftr_g.first = t;
    return t;
}

void MPIDIG_ftr_get_end(double t0)
{
    double t = ftr_now(), d = t - t0;
    ftr_g.n++;
    ftr_g.sum += d;
    if (d > ftr_g.max)
        ftr_g.max = d;
    ftr_g.last = t;
}

void MPIDIG_ftr_fence(MPIR_Win * win, int stage)
{
    if (!ftr.init) {
        ftr.init = 1;
        const char *p = getenv("MPIR_FENCE_TRACE");
        if (p && win->comm_ptr->local_size > 1) {
            snprintf(ftr.prefix, sizeof(ftr.prefix), "%s", p);
            ftr.t = calloc(FTR_MAX, sizeof(*ftr.t));
            int n = win->comm_ptr->local_size;
            ftr.off0 = calloc(4 * n, sizeof(double));
            ftr.off1 = ftr.off0 + n;
            ftr.ts0 = ftr.off0 + 2 * n;
            ftr.ts1 = ftr.off0 + 3 * n;
            ftr.win = win;
            ftr.on = 1;
            MPIDIG_ftr_on = 1;
            ftr_sync(win->comm_ptr, ftr.off0, ftr.ts0);
        }
    }
    if (!ftr.on || win != ftr.win || ftr.nf >= FTR_MAX)
        return;
    double now = ftr_now();
    ftr.t[ftr.nf][stage] = now;
    if (stage == MPIDIG_FTR_ENTER) {
        /* gets issued since the last fence exit (times as absolute local clock, converted later) */
        double *x = ftr.t[ftr.nf];
        x[3] = ftr_g.n;
        x[4] = ftr_g.sum;
        x[5] = ftr_g.max;
        x[6] = ftr_g.n ? ftr_g.first : now;
        x[7] = ftr_g.n ? ftr_g.last : now;
    }
    if (stage == MPIDIG_FTR_BARRIER_OUT) {
        ftr.nf++;
        memset(&ftr_g, 0, sizeof(ftr_g));
    }
}

void MPIDIG_ftr_free(MPIR_Win * win)
{
    if (!ftr.on || win != ftr.win)
        return;
    ftr.on = 0;
    MPIDIG_ftr_on = 0;
    MPIR_Comm *comm = win->comm_ptr;
    int n = comm->local_size, me = comm->rank, nf = ftr.nf;
    ftr_sync(comm, ftr.off1, ftr.ts1);
    double *all = NULL;
    if (me == 0)
        all = malloc((size_t) n * nf * FTR_NV * sizeof(double));
    MPIR_Gather_impl(ftr.t, nf * FTR_NV * sizeof(double), MPIR_BYTE_INTERNAL, all,
                     nf * FTR_NV * sizeof(double), MPIR_BYTE_INTERNAL, 0, comm);
    {
        int np = FTR_NP * FTR_NS * FTR_NQ + FTR_NP * FTR_NH;
        double *mine = malloc(np * sizeof(double)), *allp = NULL;
        memcpy(mine, ftr_ps, sizeof(ftr_ps));
        memcpy(mine + FTR_NP * FTR_NS * FTR_NQ, ftr_ph, sizeof(ftr_ph));
        if (me == 0)
            allp = malloc((size_t) n * np * sizeof(double));
        MPIR_Gather_impl(mine, np * sizeof(double), MPIR_BYTE_INTERNAL, allp,
                         np * sizeof(double), MPIR_BYTE_INTERNAL, 0, comm);
        if (me == 0) {
            char pf[600];
            snprintf(pf, sizeof(pf), "%s.paths", ftr.prefix);
            FILE *g = fopen(pf, "w");
            if (g) {
                fprintf(g, "# P rank pathbits sizeclass n us prog_us bcopy_us bcopy_n max_us\n"
                        "# H rank pathbits hist[log2 us buckets 0..%d]\n"
                        "# bits: 1 shm 2 native 4 mirror 8 am 16 ambatch 32 held; size <16K <64K >=64K\n",
                        FTR_NH - 1);
                for (int r = 0; r < n; r++) {
                    double *x = allp + (size_t) r * np;
                    for (int p = 0; p < FTR_NP; p++)
                        for (int sc = 0; sc < FTR_NS; sc++) {
                            double *q = x + (p * FTR_NS + sc) * FTR_NQ;
                            if (q[0] > 0)
                                fprintf(g, "P %d %d %d %.0f %.0f %.0f %.0f %.0f %.0f\n", r, p, sc,
                                        q[0], q[1], q[2], q[3], q[4], q[5]);
                        }
                    for (int p = 0; p < FTR_NP; p++) {
                        double *h = x + FTR_NP * FTR_NS * FTR_NQ + p * FTR_NH;
                        double tot = 0;
                        for (int i = 0; i < FTR_NH; i++)
                            tot += h[i];
                        if (tot == 0)
                            continue;
                        fprintf(g, "H %d %d", r, p);
                        for (int i = 0; i < FTR_NH; i++)
                            fprintf(g, " %.0f", h[i]);
                        fputc('\n', g);
                    }
                }
                fclose(g);
            }
            free(allp);
        }
        free(mine);
    }
    {
        double *alls = NULL;
        if (me == 0)
            alls = malloc((size_t) n * FTR_SHM_NV * sizeof(double));
        MPIR_Gather_impl(ftr_shm, FTR_SHM_NV * sizeof(double), MPIR_BYTE_INTERNAL, alls,
                         FTR_SHM_NV * sizeof(double), MPIR_BYTE_INTERNAL, 0, comm);
        if (me == 0) {
            char sf[600];
            snprintf(sf, sizeof(sf), "%s.shm", ftr.prefix);
            FILE *g = fopen(sf, "w");
            if (g) {
                fprintf(g, "# rank | per segment (attr_o attr_t mmap copy enq): sum_us max_us "
                        "slow_dominated | n slow slow_us slow_w_evpool slow_w_cmdl "
                        "evpool_us_in_slow cmdl_us_in_slow evpools_all evpool_us_all\n");
                for (int r = 0; r < n; r++) {
                    double *x = alls + (size_t) r * FTR_SHM_NV;
                    fprintf(g, "%d", r);
                    for (int i = 0; i < FTR_SHM_NV; i++)
                        fprintf(g, " %.0f", x[i]);
                    fputc('\n', g);
                }
                fclose(g);
            }
            free(alls);
        }
    }
    if (me != 0)
        return;
    /* local time of rank r -> rank-0 time, offset interpolated between the two syncs */
    for (int r = 0; r < n; r++) {
        double slope = ftr.ts1[r] > ftr.ts0[r] ?
            (ftr.off1[r] - ftr.off0[r]) / (ftr.ts1[r] - ftr.ts0[r]) : 0;
        for (int i = 0; i < nf * FTR_NV; i++) {
            int slot = i % FTR_NV;
            if (slot >= 3 && slot <= 5)
                continue;       /* counts and durations */
            double t = all[(size_t) r * nf * FTR_NV + i];
            double t0 = t - ftr.off0[r];
            all[(size_t) r * nf * FTR_NV + i] = t - (ftr.off0[r] + slope * (t0 - ftr.ts0[r]));
        }
    }
    /* time 0: last barrier exit of the first fence */
    double z = -1e30;
    for (int r = 0; r < n; r++)
        if (all[(size_t) r * nf * FTR_NV + 2] > z)
            z = all[(size_t) r * nf * FTR_NV + 2];
    char fn[600];
    snprintf(fn, sizeof(fn), "%s.raw", ftr.prefix);
    FILE *f = fopen(fn, "w");
    if (f) {
        fprintf(f, "# rank fence t_enter t_barrier_in t_barrier_out n_get t_get_sum t_get_max "
                "t_first_get t_last_get (s; t_* absolute on rank 0 clock, sum/max durations)\n");
        for (int r = 0; r < n; r++)
            for (int k = 0; k < nf; k++) {
                double *x = all + ((size_t) r * nf + k) * FTR_NV;
                fprintf(f, "%d %d %.6f %.6f %.6f %.0f %.6f %.6f %.6f %.6f\n", r, k,
                        (x[0] - z) * 1e-6, (x[1] - z) * 1e-6, (x[2] - z) * 1e-6, x[3], x[4] * 1e-6,
                        x[5] * 1e-6, (x[6] - z) * 1e-6, (x[7] - z) * 1e-6);
            }
        fclose(f);
    }
    snprintf(fn, sizeof(fn), "%s.summary", ftr.prefix);
    f = fopen(fn, "w");
    if (f) {
        double maxdrift = 0;
        for (int r = 0; r < n; r++) {
            double d = ftr.off1[r] - ftr.off0[r];
            if (d < 0)
                d = -d;
            if (d > maxdrift)
                maxdrift = d;
        }
        fprintf(f, "# ranks %d fences %d max clock drift between syncs %.1f us\n", n, nf,
                maxdrift);
        fprintf(f, "# fence first_enter(r) first_bin(r) last_enter(r) last_bin(r) "
                "first_bout(r) last_bout(r)  [s]\n");
        for (int k = 0; k < nf; k++) {
            double mn[3], mx[3];
            int rmn[3], rmx[3];
            for (int s = 0; s < 3; s++) {
                mn[s] = 1e30;
                mx[s] = -1e30;
                for (int r = 0; r < n; r++) {
                    double t = all[((size_t) r * nf + k) * FTR_NV + s];
                    if (t < mn[s]) {
                        mn[s] = t;
                        rmn[s] = r;
                    }
                    if (t > mx[s]) {
                        mx[s] = t;
                        rmx[s] = r;
                    }
                }
            }
            fprintf(f, "%3d %10.6f(%d) %10.6f(%d) %10.6f(%d) %10.6f(%d) %10.6f(%d) %10.6f(%d)\n",
                    k, (mn[0] - z) * 1e-6, rmn[0], (mn[1] - z) * 1e-6, rmn[1],
                    (mx[0] - z) * 1e-6, rmx[0], (mx[1] - z) * 1e-6, rmx[1],
                    (mn[2] - z) * 1e-6, rmn[2], (mx[2] - z) * 1e-6, rmx[2]);
        }
        fclose(f);
    }
    free(all);
}

int MPIDIG_mpi_win_free(MPIR_Win ** win_ptr)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_Win *win = *win_ptr;
    MPIR_FUNC_ENTER;

    MPIDIG_ACCESS_EPOCH_CHECK_NONE(win, mpi_errno, return mpi_errno);
    MPIDIG_EXPOSURE_EPOCH_CHECK_NONE(win, mpi_errno, return mpi_errno);
    MPIDIG_ftr_free(win);       /* TEST-ONLY */

    mpi_errno = MPIR_Barrier_fallback(win->comm_ptr, MPIR_COLL_ATTR_SYNC);
    if (mpi_errno != MPI_SUCCESS)
        goto fn_fail;

    win_finalize(win_ptr);
  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

int MPIDIG_mpi_win_create(void *base, MPI_Aint length, int disp_unit, MPIR_Info * info,
                          MPIR_Comm * comm_ptr, MPIR_Win ** win_ptr)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_Win *win;

    MPIR_FUNC_ENTER;

    mpi_errno = win_init(length, disp_unit, win_ptr, info, comm_ptr, MPI_WIN_FLAVOR_CREATE,
                         MPI_WIN_UNIFIED);

    if (mpi_errno != MPI_SUCCESS)
        goto fn_fail;

    win = *win_ptr;
    win->base = base;

    mpi_errno = MPIDI_NM_mpi_win_create_hook(win);
    MPIR_ERR_CHECK(mpi_errno);

#ifndef MPIDI_CH4_DIRECT_NETMOD
    mpi_errno = MPIDI_SHM_mpi_win_create_hook(win);
    MPIR_ERR_CHECK(mpi_errno);
#endif

    mpi_errno = MPIR_Barrier_fallback(win->comm_ptr, MPIR_COLL_ATTR_SYNC);

    if (mpi_errno != MPI_SUCCESS)
        goto fn_fail;

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

int MPIDIG_mpi_win_attach(MPIR_Win * win, void *base, MPI_Aint size)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_FUNC_ENTER;

    MPIR_ERR_CHKANDSTMT((win->create_flavor != MPI_WIN_FLAVOR_DYNAMIC), mpi_errno,
                        MPI_ERR_RMA_FLAVOR, goto fn_fail, "**rmaflavor");

    mpi_errno = MPIDI_NM_mpi_win_attach_hook(win, base, size);
    MPIR_ERR_CHECK(mpi_errno);

#ifndef MPIDI_CH4_DIRECT_NETMOD
    mpi_errno = MPIDI_SHM_mpi_win_attach_hook(win, base, size);
    MPIR_ERR_CHECK(mpi_errno);
#endif

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

int MPIDIG_mpi_win_allocate_shared(MPI_Aint size, int disp_unit, MPIR_Info * info_ptr,
                                   MPIR_Comm * comm_ptr, void **base_ptr, MPIR_Win ** win_ptr)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_Win *win = NULL;
    MPIR_FUNC_ENTER;

    /* return error if not all processes are on the same shared memory domain */
    if (comm_ptr->local_size > 1 &&
        (comm_ptr->node_comm == NULL || comm_ptr->node_comm->local_size < comm_ptr->local_size)) {
        *win_ptr = NULL;
        MPIR_ERR_SETANDJUMP(mpi_errno, MPI_ERR_OTHER, "**winallocnotshared");
    }

    mpi_errno = win_init(size, disp_unit, win_ptr, info_ptr, comm_ptr, MPI_WIN_FLAVOR_SHARED,
                         MPI_WIN_UNIFIED);
    MPIR_ERR_CHECK(mpi_errno);

    mpi_errno = win_shm_alloc_impl(size, disp_unit, comm_ptr, base_ptr, win_ptr, SHM_WIN_REQUIRED);
    MPIR_ERR_CHECK(mpi_errno);

    win = *win_ptr;
    win->base = *base_ptr;
    win->size = size;

    mpi_errno = MPIDI_NM_mpi_win_allocate_shared_hook(win);
    MPIR_ERR_CHECK(mpi_errno);

#ifndef MPIDI_CH4_DIRECT_NETMOD
    mpi_errno = MPIDI_SHM_mpi_win_allocate_shared_hook(win);
    MPIR_ERR_CHECK(mpi_errno);
#endif

    mpi_errno = MPIR_Barrier_fallback(comm_ptr, MPIR_COLL_ATTR_SYNC);

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    if (win_ptr && *win_ptr)
        win_finalize(win_ptr);
    goto fn_exit;
}

int MPIDIG_mpi_win_detach(MPIR_Win * win, const void *base)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_FUNC_ENTER;
    MPIR_ERR_CHKANDSTMT((win->create_flavor != MPI_WIN_FLAVOR_DYNAMIC), mpi_errno,
                        MPI_ERR_RMA_FLAVOR, goto fn_fail, "**rmaflavor");

    mpi_errno = MPIDI_NM_mpi_win_detach_hook(win, base);
    MPIR_ERR_CHECK(mpi_errno);

#ifndef MPIDI_CH4_DIRECT_NETMOD
    mpi_errno = MPIDI_SHM_mpi_win_detach_hook(win, base);
    MPIR_ERR_CHECK(mpi_errno);
#endif

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

int MPIDIG_mpi_win_allocate(MPI_Aint size, int disp_unit, MPIR_Info * info, MPIR_Comm * comm,
                            void *baseptr, MPIR_Win ** win_ptr)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_Win *win;
    void **base_ptr = (void **) baseptr;

    MPIR_FUNC_ENTER;

    mpi_errno = win_init(size, disp_unit, win_ptr, info, comm, MPI_WIN_FLAVOR_ALLOCATE,
                         MPI_WIN_UNIFIED);

    if (mpi_errno != MPI_SUCCESS)
        goto fn_fail;

    mpi_errno = win_shm_alloc_impl(size, disp_unit, comm, base_ptr, win_ptr, SHM_WIN_OPTIONAL);
    if (mpi_errno != MPI_SUCCESS)
        goto fn_fail;

    win = *win_ptr;
    win->base = *(void **) baseptr;
    win->size = size;

    mpi_errno = MPIDI_NM_mpi_win_allocate_hook(win);
    MPIR_ERR_CHECK(mpi_errno);

#ifndef MPIDI_CH4_DIRECT_NETMOD
    mpi_errno = MPIDI_SHM_mpi_win_allocate_hook(win);
    MPIR_ERR_CHECK(mpi_errno);
#endif

    mpi_errno = MPIR_Barrier_fallback(comm, MPIR_COLL_ATTR_SYNC);

    if (mpi_errno != MPI_SUCCESS)
        goto fn_fail;

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    if (win_ptr)
        win_finalize(win_ptr);
    goto fn_exit;
}

int MPIDIG_mpi_win_create_dynamic(MPIR_Info * info, MPIR_Comm * comm, MPIR_Win ** win_ptr)
{
    int mpi_errno = MPI_SUCCESS;
    int rc = MPI_SUCCESS;

    MPIR_FUNC_ENTER;

    MPIR_Win *win;

    rc = win_init(0, 1, win_ptr, info, comm, MPI_WIN_FLAVOR_DYNAMIC, MPI_WIN_UNIFIED);

    if (rc != MPI_SUCCESS)
        goto fn_fail;

    win = *win_ptr;
    win->base = MPI_BOTTOM;

    mpi_errno = MPIDI_NM_mpi_win_create_dynamic_hook(win);
    MPIR_ERR_CHECK(mpi_errno);

#ifndef MPIDI_CH4_DIRECT_NETMOD
    mpi_errno = MPIDI_SHM_mpi_win_create_dynamic_hook(win);
    MPIR_ERR_CHECK(mpi_errno);
#endif

    mpi_errno = MPIR_Barrier_fallback(comm, MPIR_COLL_ATTR_SYNC);

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}
