/*
 * Copyright (C) by Argonne National Laboratory
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mpidimpl.h"
#include "ofi_impl.h"
#include "ofi_noinline.h"

static MPIDI_OFI_pack_chunk *create_chunk(void *pack_buffer, MPI_Aint unpack_size,
                                          MPI_Aint unpack_offset, MPIDI_OFI_win_request_t * winreq)
{
    MPIDI_OFI_pack_chunk *chunk = MPL_malloc(sizeof(MPIDI_OFI_chunk_request), MPL_MEM_RMA);
    if (chunk == NULL)
        return NULL;

    chunk->pack_buffer = pack_buffer;
    chunk->unpack_size = unpack_size;
    chunk->unpack_offset = unpack_offset;

    /* prepend to chunk list */
    chunk->next = winreq->chunks;
    winreq->chunks = chunk;

    return chunk;
}

void MPIDI_OFI_complete_chunks(MPIDI_OFI_win_request_t * winreq)
{
    MPIDI_OFI_pack_chunk *chunk = winreq->chunks;
    int vci = winreq->vci_local;

    while (chunk) {
        if (chunk->unpack_size > 0) {
            MPI_Aint actual_unpack_bytes;
            MPIR_Typerep_unpack(chunk->pack_buffer,
                                chunk->unpack_size, winreq->noncontig.get.origin.addr,
                                winreq->noncontig.get.origin.count,
                                winreq->noncontig.get.origin.datatype, chunk->unpack_offset,
                                &actual_unpack_bytes, MPIR_TYPEREP_FLAG_NONE);
            MPIR_Assert(chunk->unpack_size == actual_unpack_bytes);
        }

        MPIDI_OFI_pack_chunk *next = chunk->next;
        MPIDU_genq_private_pool_free_cell(MPIDI_global.per_vci[vci].pack_buf_pool,
                                          chunk->pack_buffer);
        MPL_free(chunk);
        chunk = next;
    }

    winreq->chunks = NULL;
}

int MPIDI_OFI_nopack_putget(const void *origin_addr, MPI_Aint origin_count,
                            MPI_Datatype origin_datatype, int target_rank,
                            MPI_Aint target_count, MPI_Datatype target_datatype,
                            MPIDI_OFI_target_mr_t target_mr, MPIR_Win * win,
                            MPIDI_av_entry_t * addr, int rma_type, MPIR_Request ** sigreq)
{
    int mpi_errno = MPI_SUCCESS;
    uint64_t flags;
    struct fi_msg_rma msg;
    struct fi_rma_iov riov;
    struct iovec iov;
    size_t origin_bytes;
    int vci = MPIDI_WIN(win, am_vci);
    int vci_target = MPIDI_WIN_TARGET_VCI(win, target_rank);

    /* used for GPU buffer registration */
    MPIR_Datatype_get_size_macro(origin_datatype, origin_bytes);
    origin_bytes *= origin_count;

    /* allocate target iovecs */
    struct iovec *target_iov;
    MPI_Aint total_target_iov_len;
    MPI_Aint target_len;
    MPI_Aint target_iov_offset = 0;
    MPIR_Typerep_get_iov_len(target_count, target_datatype, &total_target_iov_len);
    target_len = MPL_MIN(total_target_iov_len, MPIR_CVAR_CH4_OFI_RMA_IOVEC_MAX);
    target_iov = MPL_malloc(sizeof(struct iovec) * target_len, MPL_MEM_RMA);

    /* allocate origin iovecs */
    struct iovec *origin_iov;
    MPI_Aint total_origin_iov_len;
    MPI_Aint origin_len;
    MPI_Aint origin_iov_offset = 0;
    MPIR_Typerep_get_iov_len(origin_count, origin_datatype, &total_origin_iov_len);
    origin_len = MPL_MIN(total_origin_iov_len, MPIR_CVAR_CH4_OFI_RMA_IOVEC_MAX);
    origin_iov = MPL_malloc(sizeof(struct iovec) * origin_len, MPL_MEM_RMA);

    if (sigreq) {
        flags = FI_COMPLETION | FI_DELIVERY_COMPLETE;
    } else {
        flags = FI_DELIVERY_COMPLETE;
    }

    void *desc = NULL;
    int nic_target = MPIDI_OFI_get_pref_nic(win->comm_ptr, target_rank);

    MPIDI_OFI_gpu_rma_register(origin_addr, origin_bytes, NULL, win, nic_target, &desc);

    int i = 0, j = 0;
    size_t msg_len;
    while (i < total_origin_iov_len && j < total_target_iov_len) {
        MPI_Aint origin_cur = i % origin_len;
        MPI_Aint target_cur = j % target_len;
        if (i == origin_iov_offset)
            MPIDI_OFI_load_iov(origin_addr, origin_count, origin_datatype, origin_len,
                               &origin_iov_offset, origin_iov);
        if (j == target_iov_offset)
            MPIDI_OFI_load_iov((const void *) (uintptr_t) target_mr.addr, target_count,
                               target_datatype, target_len, &target_iov_offset, target_iov);

        msg_len = MPL_MIN(origin_iov[origin_cur].iov_len, target_iov[target_cur].iov_len);

        msg.desc = &desc;
        msg.addr = MPIDI_OFI_av_to_phys(addr, vci, 0, vci_target, nic_target);
        msg.context = NULL;
        msg.data = 0;
        msg.msg_iov = &iov;
        msg.iov_count = 1;
        msg.rma_iov = &riov;
        msg.rma_iov_count = 1;
        iov.iov_base = origin_iov[origin_cur].iov_base;
        iov.iov_len = msg_len;
        riov.addr = (uintptr_t) target_iov[target_cur].iov_base;
        riov.len = msg_len;
        riov.key = target_mr.mr_key;
        MPIDI_OFI_INIT_CHUNK_CONTEXT(win, sigreq);
        if (rma_type == MPIDI_OFI_PUT) {
            MPIDI_OFI_CALL_RETRY(fi_writemsg(MPIDI_OFI_WIN(win).ep, &msg, flags), vci, rdma_write);
        } else {        /* MPIDI_OFI_GET */
            MPIDI_OFI_CALL_RETRY(fi_readmsg(MPIDI_OFI_WIN(win).ep, &msg, flags), vci, rdma_write);
        }

        if (msg_len < origin_iov[origin_cur].iov_len) {
            origin_iov[origin_cur].iov_base = (char *) origin_iov[origin_cur].iov_base + msg_len;
            origin_iov[origin_cur].iov_len -= msg_len;
        } else {
            i++;
        }

        if (msg_len < target_iov[target_cur].iov_len) {
            target_iov[target_cur].iov_base = (char *) target_iov[target_cur].iov_base + msg_len;
            target_iov[target_cur].iov_len -= msg_len;
        } else {
            j++;
        }
    }
    MPIR_Assert(i == total_origin_iov_len);
    MPIR_Assert(j == total_target_iov_len);
    MPL_free(origin_iov);
    MPL_free(target_iov);

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

static int issue_packed_put(MPIR_Win * win, MPIDI_OFI_win_request_t * req)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_Request **sigreq = req->sigreq;
    MPI_Aint actual_pack_bytes;
    struct fi_msg_rma msg;
    struct iovec iov;
    struct fi_rma_iov riov;
    uint64_t flags;
    void *pack_buffer;
    int vci = req->vci_local;
    int vci_target = req->vci_target;
    int nic_target = req->nic_target;

    if (sigreq)
        flags = FI_COMPLETION | FI_DELIVERY_COMPLETE;
    else
        flags = FI_DELIVERY_COMPLETE;

    int j = req->noncontig.put.target.iov_cur;
    size_t msg_len;
    while (req->noncontig.put.origin.pack_offset < req->noncontig.put.origin.total_bytes) {
        MPIDU_genq_private_pool_alloc_cell(MPIDI_global.per_vci[vci].pack_buf_pool, &pack_buffer);
        if (pack_buffer == NULL)
            break;

        MPI_Aint target_cur = j % req->noncontig.put.target.iov_len;
        if (j == req->noncontig.put.target.iov_offset)
            MPIDI_OFI_load_iov(req->noncontig.put.target.base,
                               req->noncontig.put.target.count,
                               req->noncontig.put.target.datatype,
                               req->noncontig.put.target.iov_len,
                               &req->noncontig.put.target.iov_offset,
                               req->noncontig.put.target.iov);

        msg_len =
            MPL_MIN(MPIDI_OFI_DEFAULT_SHORT_SEND_SIZE,
                    req->noncontig.put.target.iov[target_cur].iov_len);
        /* load the pack buffer */
        MPIR_Typerep_pack(req->noncontig.put.origin.addr, req->noncontig.put.origin.count,
                          req->noncontig.put.origin.datatype,
                          req->noncontig.put.origin.pack_offset, pack_buffer,
                          msg_len, &actual_pack_bytes, MPIR_TYPEREP_FLAG_NONE);
        MPIR_Assert(msg_len == actual_pack_bytes);

        MPIDI_OFI_pack_chunk *chunk = create_chunk(pack_buffer, 0, 0, req);
        MPIR_ERR_CHKANDSTMT(chunk == NULL, mpi_errno, MPI_ERR_NO_MEM, goto fn_fail, "**nomem");

        msg.desc = NULL;
        msg.addr =
            MPIDI_OFI_av_to_phys(req->noncontig.put.target.addr, vci, 0, vci_target, nic_target);
        msg.context = NULL;
        msg.data = 0;
        msg.msg_iov = &iov;
        msg.iov_count = 1;
        msg.rma_iov = &riov;
        msg.rma_iov_count = 1;
        iov.iov_base = pack_buffer;
        iov.iov_len = msg_len;
        riov.addr = (uintptr_t) req->noncontig.put.target.iov[target_cur].iov_base;
        riov.len = msg_len;
        riov.key = req->noncontig.put.target.key;

        MPIDI_OFI_INIT_CHUNK_CONTEXT(win, sigreq);
        MPIDI_OFI_CALL_RETRY(fi_writemsg(MPIDI_OFI_WIN(win).ep, &msg, flags), vci, rdma_write);
        req->noncontig.put.origin.pack_offset += msg_len;

        if (msg_len < req->noncontig.put.target.iov[target_cur].iov_len) {
            req->noncontig.put.target.iov[target_cur].iov_base =
                (char *) req->noncontig.put.target.iov[target_cur].iov_base + msg_len;
            req->noncontig.put.target.iov[target_cur].iov_len -= msg_len;
        } else {
            j++;
        }
    }

    /* not finished. update our place in the target iov array for later. */
    if (req->noncontig.put.origin.pack_offset < req->noncontig.put.origin.total_bytes) {
        req->noncontig.put.target.iov_cur = j;
    } else {
        /* finished issuing. move from deferredQ to syncQ. */
        DL_DELETE(MPIDI_OFI_WIN(win).deferredQ, req);
        req->next = MPIDI_OFI_WIN(win).syncQ;
        MPIDI_OFI_WIN(win).syncQ = req;
        MPL_free(req->noncontig.put.target.iov);
        /* complete sigreq */
        MPIDI_OFI_sigreq_complete(req->sigreq);

    }

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

static int issue_packed_get(MPIR_Win * win, MPIDI_OFI_win_request_t * req)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_Request **sigreq = req->sigreq;
    struct fi_msg_rma msg;
    struct iovec iov;
    struct fi_rma_iov riov;
    uint64_t flags;
    void *pack_buffer;
    int vci = req->vci_local;
    int vci_target = req->vci_target;
    int nic_target = req->nic_target;

    if (sigreq)
        flags = FI_COMPLETION | FI_DELIVERY_COMPLETE;
    else
        flags = FI_DELIVERY_COMPLETE;

    int j = req->noncontig.get.target.iov_cur;
    size_t msg_len;
    while (req->noncontig.get.origin.pack_offset < req->noncontig.get.origin.total_bytes) {
        MPIDU_genq_private_pool_alloc_cell(MPIDI_global.per_vci[vci].pack_buf_pool, &pack_buffer);
        if (pack_buffer == NULL)
            break;

        MPI_Aint target_cur = j % req->noncontig.get.target.iov_len;
        if (j == req->noncontig.get.target.iov_offset)
            MPIDI_OFI_load_iov(req->noncontig.get.target.base,
                               req->noncontig.get.target.count,
                               req->noncontig.get.target.datatype,
                               req->noncontig.get.target.iov_len,
                               &req->noncontig.get.target.iov_offset,
                               req->noncontig.get.target.iov);

        msg_len =
            MPL_MIN(MPIDI_OFI_DEFAULT_SHORT_SEND_SIZE,
                    req->noncontig.get.target.iov[target_cur].iov_len);

        MPIDI_OFI_pack_chunk *chunk =
            create_chunk(pack_buffer, msg_len, req->noncontig.get.origin.pack_offset, req);
        MPIR_ERR_CHKANDSTMT(chunk == NULL, mpi_errno, MPI_ERR_NO_MEM, goto fn_fail, "**nomem");

        msg.desc = NULL;
        msg.addr =
            MPIDI_OFI_av_to_phys(req->noncontig.get.target.addr, vci, 0, vci_target, nic_target);
        msg.context = NULL;
        msg.data = 0;
        msg.msg_iov = &iov;
        msg.iov_count = 1;
        msg.rma_iov = &riov;
        msg.rma_iov_count = 1;
        iov.iov_base = pack_buffer;
        iov.iov_len = msg_len;
        riov.addr = (uintptr_t) req->noncontig.get.target.iov[target_cur].iov_base;
        riov.len = msg_len;
        riov.key = req->noncontig.get.target.key;
        MPIDI_OFI_INIT_CHUNK_CONTEXT(win, sigreq);
        MPIDI_OFI_CALL_RETRY(fi_readmsg(MPIDI_OFI_WIN(win).ep, &msg, flags), vci, rdma_write);
        req->noncontig.get.origin.pack_offset += msg_len;

        if (msg_len < req->noncontig.get.target.iov[target_cur].iov_len) {
            req->noncontig.get.target.iov[target_cur].iov_base =
                (char *) req->noncontig.get.target.iov[target_cur].iov_base + msg_len;
            req->noncontig.get.target.iov[target_cur].iov_len -= msg_len;
        } else {
            j++;
        }
    }

    /* not finished. update our place in the target iov array for later. */
    if (req->noncontig.get.origin.pack_offset < req->noncontig.get.origin.total_bytes) {
        req->noncontig.get.target.iov_cur = j;
    } else {
        /* finished issuing. move from deferredQ to syncQ. */
        DL_DELETE(MPIDI_OFI_WIN(win).deferredQ, req);
        req->next = MPIDI_OFI_WIN(win).syncQ;
        MPIDI_OFI_WIN(win).syncQ = req;
        MPL_free(req->noncontig.get.target.iov);

        /* complete sigreq */
        MPIDI_OFI_sigreq_complete(req->sigreq);
    }

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

int MPIDI_OFI_pack_put(const void *origin_addr, MPI_Aint origin_count,
                       MPI_Datatype origin_datatype, int target_rank,
                       MPI_Aint target_count, MPI_Datatype target_datatype,
                       MPIDI_OFI_target_mr_t target_mr, MPIR_Win * win,
                       MPIDI_av_entry_t * addr, MPIR_Request ** sigreq)
{
    int mpi_errno = MPI_SUCCESS;
    size_t origin_bytes;

    MPIR_Datatype_get_size_macro(origin_datatype, origin_bytes);
    origin_bytes *= origin_count;

    /* allocate request */
    MPIDI_OFI_win_request_t *req = MPIDI_OFI_win_request_create();
    MPIR_ERR_CHKANDSTMT((req) == NULL, mpi_errno, MPIX_ERR_NOREQ, goto fn_fail, "**nomemreq");
    req->vci_local = MPIDI_WIN(win, am_vci);
    req->vci_target = MPIDI_WIN_TARGET_VCI(win, target_rank);
    req->nic_target = MPIDI_OFI_get_pref_nic(win->comm_ptr, target_rank);
    req->sigreq = sigreq;

    /* allocate target iovecs */
    struct iovec *target_iov;
    MPI_Aint total_target_iov_len;
    MPI_Aint target_len;
    MPIR_Typerep_get_iov_len(target_count, target_datatype, &total_target_iov_len);
    target_len = MPL_MIN(total_target_iov_len, MPIR_CVAR_CH4_OFI_RMA_IOVEC_MAX);
    target_iov = MPL_malloc(sizeof(struct iovec) * target_len, MPL_MEM_RMA);

    /* put on deferred list */
    DL_APPEND(MPIDI_OFI_WIN(win).deferredQ, req);
    req->rma_type = MPIDI_OFI_PUT;
    req->chunks = NULL;

    /* origin */
    req->noncontig.put.origin.addr = origin_addr;
    req->noncontig.put.origin.count = origin_count;
    req->noncontig.put.origin.datatype = origin_datatype;
    MPIR_Datatype_add_ref_if_not_builtin(origin_datatype);
    req->noncontig.put.origin.pack_offset = 0;
    req->noncontig.put.origin.total_bytes = origin_bytes;

    /* target */
    req->noncontig.put.target.base = (void *) (uintptr_t) target_mr.addr;
    req->noncontig.put.target.count = target_count;
    req->noncontig.put.target.datatype = target_datatype;
    MPIR_Datatype_add_ref_if_not_builtin(target_datatype);
    req->noncontig.put.target.iov = target_iov;
    req->noncontig.put.target.iov_len = target_len;
    req->noncontig.put.target.iov_offset = 0;
    req->noncontig.put.target.iov_cur = 0;
    req->noncontig.put.target.addr = addr;
    req->noncontig.put.target.key = target_mr.mr_key;

    mpi_errno = issue_packed_put(win, req);

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

int MPIDI_OFI_pack_get(void *origin_addr, MPI_Aint origin_count,
                       MPI_Datatype origin_datatype, int target_rank,
                       MPI_Aint target_count, MPI_Datatype target_datatype,
                       MPIDI_OFI_target_mr_t target_mr, MPIR_Win * win,
                       MPIDI_av_entry_t * addr, MPIR_Request ** sigreq)
{
    int mpi_errno = MPI_SUCCESS;
    size_t origin_bytes;

    MPIR_Datatype_get_size_macro(origin_datatype, origin_bytes);
    origin_bytes *= origin_count;

    /* allocate request */
    MPIDI_OFI_win_request_t *req = MPIDI_OFI_win_request_create();
    MPIR_ERR_CHKANDSTMT((req) == NULL, mpi_errno, MPIX_ERR_NOREQ, goto fn_fail, "**nomemreq");
    req->vci_local = MPIDI_WIN(win, am_vci);
    req->vci_target = MPIDI_WIN_TARGET_VCI(win, target_rank);
    req->nic_target = MPIDI_OFI_get_pref_nic(win->comm_ptr, target_rank);
    req->sigreq = sigreq;

    /* allocate target iovecs */
    struct iovec *target_iov;
    MPI_Aint total_target_iov_len;
    MPI_Aint target_len;
    MPIR_Typerep_get_iov_len(target_count, target_datatype, &total_target_iov_len);
    target_len = MPL_MIN(total_target_iov_len, MPIR_CVAR_CH4_OFI_RMA_IOVEC_MAX);
    target_iov = MPL_malloc(sizeof(struct iovec) * target_len, MPL_MEM_RMA);

    /* put on deferred list */
    DL_APPEND(MPIDI_OFI_WIN(win).deferredQ, req);
    req->rma_type = MPIDI_OFI_GET;
    req->chunks = NULL;

    /* origin */
    req->noncontig.get.origin.addr = origin_addr;
    req->noncontig.get.origin.count = origin_count;
    req->noncontig.get.origin.datatype = origin_datatype;
    MPIR_Datatype_add_ref_if_not_builtin(origin_datatype);
    req->noncontig.get.origin.pack_offset = 0;
    req->noncontig.get.origin.total_bytes = origin_bytes;

    /* target */
    req->noncontig.get.target.base = (void *) (uintptr_t) target_mr.addr;
    req->noncontig.get.target.count = target_count;
    req->noncontig.get.target.datatype = target_datatype;
    MPIR_Datatype_add_ref_if_not_builtin(target_datatype);
    req->noncontig.get.target.iov = target_iov;
    req->noncontig.get.target.iov_len = target_len;
    req->noncontig.get.target.iov_offset = 0;
    req->noncontig.get.target.iov_cur = 0;
    req->noncontig.get.target.addr = addr;
    req->noncontig.get.target.key = target_mr.mr_key;

    mpi_errno = issue_packed_get(win, req);

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

int MPIDI_OFI_issue_deferred_rma(MPIR_Win * win)
{
    int mpi_errno = MPI_SUCCESS;
    MPIDI_OFI_win_request_t *req = MPIDI_OFI_WIN(win).deferredQ;

    while (req) {
        /* free temporary buffers */
        MPIDI_OFI_complete_chunks(req);

        switch (req->rma_type) {
            case MPIDI_OFI_PUT:
                mpi_errno = issue_packed_put(win, req);
                MPIR_ERR_CHECK(mpi_errno);
                break;
            case MPIDI_OFI_GET:
                mpi_errno = issue_packed_get(win, req);
                MPIR_ERR_CHECK(mpi_errno);
                break;
            default:
                MPIR_Assert(0);
        }
        req = req->next;
    }

  fn_exit:
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

/* -- active message fallback using mirror buffers -- */

/* assumptions:
 * 1. both origin and target datatypes are contig
 * 2. data_sz <= MPIDI_OFI_global.max_msg_size
 */

/* Get using AM mirror buffer -
 * 1. Origin send am MPIDI_OFI_GET_REQ
 * 2. Target async localcopy to mirror buffer
 * 3. Target send am MPIDI_OFI_GET_ACK
 * 4. Origin RDMA read
 * 5. Origin complete
 */

/* TEST-ONLY mirror stats and switches (env MPIR_MIRROR_STATS, MPIR_MIRROR_COPY=async|sync|none) */
#include <time.h>
static int mst_init_done, mst_on, mst_copy_mode;        /* 0 async, 1 sync, 2 none */
struct mst {
    long n_req, n_get;
    double t_target_sum, t_target_max;  /* get req arrival -> ack sent */
    double t_ack_sum, t_ack_max;        /* origin: req sent -> ack arrived */
    double t_read_sum, t_read_max;      /* origin: ack arrived -> complete */
    long tgt_pending, tgt_pending_max, org_pending, org_pending_max;
};
static struct mst mst;

/* TEST-ONLY timestamped trace. Env MPIR_MIRROR_TRACE=<dir>: each process writes
 * <dir>/trace.<world rank> when its first mirror window is freed. Times are us since the exit of
 * the first fence on a mirror window (a collective point, so ranks line up to within the fence
 * skew); "abs0" gives that point in CLOCK_REALTIME us.
 *   bins: 10 ms; per bin the counters MTR_C_* and the max of pending target copies (tgt_pend) and
 *         of mirror gets in flight at the origin (org_infly)
 *   events: fence/flush enter and exit, TC sync bursts (a = cumulative held gets), async-pass gaps
 *           longer than 1 ms with target copies pending on both sides (a = gap us, b = pending)
 */
#define MTR_BIN_US 10000.0
#define MTR_NBINS 30000
#define MTR_NEV 200000
int MPIDI_OFI_mtr_on;
static int mtr_init_done, mtr_dumped;
static char mtr_dir[512];
static double mtr_t0 = -1, mtr_abs0, mtr_tpre[16];
static int mtr_npre, mtr_tpre_type[16];
static uint32_t (*mtr_bins)[MTR_C_NUM + 2];
static int mtr_maxbin = -1;
static struct mtr_ev {
    double t, a, b;
    int type;
} *mtr_ev;
static int mtr_nev;
static double mtr_pass_end_t;
static long mtr_pass_end_pend;

static double mtr_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

static void mtr_init(void)
{
    if (mtr_init_done)
        return;
    mtr_init_done = 1;
    const char *d = getenv("MPIR_MIRROR_TRACE");
    if (!d)
        return;
    snprintf(mtr_dir, sizeof(mtr_dir), "%s", d);
    mtr_bins = calloc(MTR_NBINS, sizeof(*mtr_bins));
    mtr_ev = malloc(MTR_NEV * sizeof(*mtr_ev));
    if (mtr_bins && mtr_ev)
        MPIDI_OFI_mtr_on = 1;
}

static int mtr_bin(double now)
{
    if (mtr_t0 < 0)
        return -1;
    int b = (int) ((now - mtr_t0) / MTR_BIN_US);
    if (b < 0 || b >= MTR_NBINS)
        return -1;
    if (b > mtr_maxbin)
        mtr_maxbin = b;
    return b;
}

void MPIDI_OFI_mtr_fence(int is_exit)
{
    mtr_init();
    if (MPIDI_OFI_mtr_on)
        MPIDI_OFI_mtr_event(is_exit ? MTR_E_FENCE_OUT : MTR_E_FENCE_IN, 0, 0);
}

void MPIDI_OFI_mtr_cnt_slow(int c)
{
    int b = mtr_bin(mtr_now());
    if (b >= 0)
        mtr_bins[b][c]++;
}

static void mtr_max(int slot, long v)
{
    int b = mtr_bin(mtr_now());
    if (b >= 0 && v > (long) mtr_bins[b][MTR_C_NUM + slot])
        mtr_bins[b][MTR_C_NUM + slot] = (uint32_t) v;
}

void MPIDI_OFI_mtr_event(int type, double a, double b)
{
    double now = mtr_now();
    if (type == MTR_E_FENCE_OUT && mtr_t0 < 0) {
        /* time origin: first fence exit */
        struct timespec rt;
        clock_gettime(CLOCK_REALTIME, &rt);
        mtr_t0 = now;
        mtr_abs0 = rt.tv_sec * 1e6 + rt.tv_nsec * 1e-3;
        for (int i = 0; i < mtr_npre && mtr_nev < MTR_NEV; i++) {
            mtr_ev[mtr_nev].t = mtr_tpre[i] - mtr_t0;
            mtr_ev[mtr_nev].type = mtr_tpre_type[i];
            mtr_ev[mtr_nev].a = mtr_ev[mtr_nev].b = 0;
            mtr_nev++;
        }
    } else if (mtr_t0 < 0) {
        if (mtr_npre < 16) {
            mtr_tpre_type[mtr_npre] = type;
            mtr_tpre[mtr_npre++] = now;
        }
        return;
    }
    if (mtr_nev < MTR_NEV) {
        mtr_ev[mtr_nev].t = now - mtr_t0;
        mtr_ev[mtr_nev].type = type;
        mtr_ev[mtr_nev].a = a;
        mtr_ev[mtr_nev].b = b;
        mtr_nev++;
    }
}

static void mtr_dump(void)
{
    if (!MPIDI_OFI_mtr_on || mtr_dumped)
        return;
    mtr_dumped = 1;
    char fn[600];
    snprintf(fn, sizeof(fn), "%s/trace.%d", mtr_dir, MPIR_Process.rank);
    FILE *f = fopen(fn, "w");
    if (!f)
        return;
    static const char *en[] = { "fence_in", "fence_out", "flush_in", "flush_out", "burst", "gap",
        "win_create", "win_free"
    };
    fprintf(f, "# rank %d abs0 %.0f bin_us %.0f nev %d\n", MPIR_Process.rank, mtr_abs0,
            MTR_BIN_US, mtr_nev);
    for (int i = 0; i < mtr_nev; i++)
        fprintf(f, "E %.1f %s %.1f %.1f\n", mtr_ev[i].t, en[mtr_ev[i].type], mtr_ev[i].a,
                mtr_ev[i].b);
    fprintf(f, "# B bin getcall msend ackrecv readdone arrive acksent prog pass pass_pend "
            "tgt_pend_max org_infly_max\n");
    for (int b = 0; b <= mtr_maxbin; b++) {
        fprintf(f, "B %d", b);
        for (int c = 0; c < MTR_C_NUM + 2; c++)
            fprintf(f, " %u", mtr_bins[b][c]);
        fputc('\n', f);
    }
    fclose(f);
}
static long mw_sent, mw_acked, mw_done, mw_tgt_recv, mw_tgt_ack;      /* TEST-ONLY watch */
static double mst_now(void);
/* TEST-ONLY async pass stats while target copies are pending */
static long ps_passes, ps_with_done, ps_done, ps_done_max, ps_pass_done;
static double ps_gap_sum, ps_gap_max, ps_t_last;
extern long MPIR_T_blocking_copy_n;
extern double MPIR_T_blocking_copy_us;
void MPIDI_OFI_mirror_pass_begin(void)
{
    ps_pass_done = 0;
    if (MPIDI_OFI_mtr_on) {
        double now = mtr_now();
        MPIDI_OFI_mtr_cnt_slow(MTR_C_PASS);
        if (mst.tgt_pending > 0)
            MPIDI_OFI_mtr_cnt_slow(MTR_C_PASS_PEND);
        if (mtr_pass_end_pend > 0 && mst.tgt_pending > 0 && now - mtr_pass_end_t > 1000)
            MPIDI_OFI_mtr_event(MTR_E_GAP, now - mtr_pass_end_t, (double) mst.tgt_pending);
    }
}

void MPIDI_OFI_mirror_pass_end(void)
{
    if (MPIDI_OFI_mtr_on) {
        mtr_pass_end_t = mtr_now();
        mtr_pass_end_pend = mst.tgt_pending;
    }
    if (mst.tgt_pending == 0 && ps_pass_done == 0) {
        ps_t_last = 0;
        return;
    }
    double now = mst_now();
    if (ps_t_last > 0) {
        double gap = now - ps_t_last;
        ps_gap_sum += gap;
        if (gap > ps_gap_max)
            ps_gap_max = gap;
        ps_passes++;
    }
    ps_t_last = now;
    if (ps_pass_done) {
        ps_with_done++;
        ps_done += ps_pass_done;
        if (ps_pass_done > ps_done_max)
            ps_done_max = ps_pass_done;
    }
}
static int *mw_a_sent, *mw_a_acked, *mw_a_recv, *mw_a_acksent, mw_n;   /* per peer */
static void mw_arr(MPIR_Win * win)
{
    if (!mw_a_sent) {
        mw_n = win->comm_ptr->local_size;
        mw_a_sent = MPL_calloc(4 * mw_n, sizeof(int), MPL_MEM_OTHER);
        mw_a_acked = mw_a_sent + mw_n;
        mw_a_recv = mw_a_sent + 2 * mw_n;
        mw_a_acksent = mw_a_sent + 3 * mw_n;
    }
}
static void mw_print_arr(int rank)
{
    if (!mw_a_sent)
        return;
    char *names[4] = { "sent", "acked", "recv", "acksent" };
    for (int k = 0; k < 4; k++) {
        char buf[4096];
        int off = snprintf(buf, sizeof(buf), "MW_ARR rank %d %s", rank, names[k]);
        for (int i = 0; i < mw_n && off < (int) sizeof(buf) - 16; i++)
            off += snprintf(buf + off, sizeof(buf) - off, " %d", mw_a_sent[k * mw_n + i]);
        printf("%s\n", buf);
    }
    fflush(stdout);
}
extern long MPIDI_OFI_async_q_len, MPIDI_OFI_async_q_max, MPIDI_OFI_async_polls;
static double mst_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

static void mst_init(void)
{
    if (mst_init_done)
        return;
    mst_init_done = 1;
    mtr_init();
    mst_on = getenv("MPIR_MIRROR_STATS") != NULL;
    const char *c = getenv("MPIR_MIRROR_COPY");
    mst_copy_mode = !c ? 0 : !strcmp(c, "sync") ? 1 : !strcmp(c, "none") ? 2 : 0;
}

static MPIR_Win *mst_watch_win;
static double mst_last_activity, mst_last_report;

void MPIDI_OFI_mirror_stats_print(MPIR_Win * win)
{
    MPIDI_OFI_MTR_EV(MTR_E_WIN_FREE, 0, 0);
    mtr_dump();
    if (mst_watch_win == win)
        mst_watch_win = NULL;
    mst_init();
    if (!mst_on)
        return;
    printf("MIRROR_STATS rank %d copy %d n_req %ld tgt_us_mean %.1f tgt_us_max %.1f "
           "n_get %ld ack_us_mean %.1f ack_us_max %.1f read_us_mean %.1f read_us_max %.1f "
           "tgt_pend_max %ld org_pend_max %ld asyncq_max %ld polls %ld pass_n %ld pass_gap_us %.1f "
           "pass_gap_max_us %.0f done_per_pass %.2f done_pass_max %ld bcopy_n %ld bcopy_us_mean %.1f "
           "bcopy_s %.2f\n",
           win->comm_ptr->rank, mst_copy_mode, mst.n_req,
           mst.n_req ? mst.t_target_sum / mst.n_req : 0, mst.t_target_max, mst.n_get,
           mst.n_get ? mst.t_ack_sum / mst.n_get : 0, mst.t_ack_max,
           mst.n_get ? mst.t_read_sum / mst.n_get : 0, mst.t_read_max,
           mst.tgt_pending_max, mst.org_pending_max, MPIDI_OFI_async_q_max,
           MPIDI_OFI_async_polls, ps_passes, ps_passes ? ps_gap_sum / ps_passes : 0.0, ps_gap_max,
           ps_with_done ? (double) ps_done / ps_with_done : 0.0, ps_done_max,
           MPIR_T_blocking_copy_n,
           MPIR_T_blocking_copy_n ? MPIR_T_blocking_copy_us / MPIR_T_blocking_copy_n : 0.0,
           MPIR_T_blocking_copy_us * 1e-6);
    fflush(stdout);
    memset(&mst, 0, sizeof(mst));
    MPIDI_OFI_async_q_max = 0;
    MPIDI_OFI_async_polls = 0;
}

#define MST_MAX(a, b) do { if ((b) > (a)) (a) = (b); } while (0)

/* TEST-ONLY hang watchdog, called from MPIDI_OFI_async_progress: if mirror gets are outstanding
 * (as origin or target) and none completed for 3 s, print the state every 3 s */
void MPIDI_OFI_tc_watch_print(MPIR_Win * win, char *buf, int len);

struct MPIDI_OFI_mirror_get {
    MPIR_Win *win;
    int target_rank;
    MPI_Aint data_sz;
    void *origin_addr;
    MPI_Aint target_offset;
    MPIR_Request *req;
    struct MPIDI_OFI_mirror_get *next;  /* in MPIDI_OFI_WIN(win).mirror_pending */
    int tc_slot;                /* traffic control ring slot, -1 if none */
    double t_send, t_ack;       /* TEST-ONLY */
};

struct get_hdr {
    uint64_t win_id;
    int origin_rank;
    void *origin_context;
    MPI_Aint target_offset;
    MPI_Aint data_sz;
};

/* origin side - send the GET_REQ of a mirror get. Called under the lock of the window's
 * am_vci. */
static int mirror_get_send(struct MPIDI_OFI_mirror_get *origin_context)
{
    MPIR_Win *win = origin_context->win;
    int target_rank = origin_context->target_rank;

    struct get_hdr am_hdr;
    am_hdr.win_id = MPIDIG_WIN(win, win_id);
    am_hdr.origin_rank = win->comm_ptr->rank;
    am_hdr.origin_context = origin_context;
    am_hdr.data_sz = origin_context->data_sz;
    am_hdr.target_offset = origin_context->target_offset;

    MPIDI_OFI_WIN(win).mirror_infly++;
    MPIDI_OFI_MTR_CNT(MTR_C_MSEND);
    if (MPIDI_OFI_mtr_on)
        mtr_max(1, MPIDI_OFI_WIN(win).mirror_infly);
    mw_sent++;
    mw_arr(win);
    mw_a_sent[target_rank]++;
    mst_watch_win = win;
    mst_last_activity = mst_now();
    if (mst_on) {
        origin_context->t_send = mst_now();
    }
    return MPIDI_NM_am_send_hdr(target_rank, win->comm_ptr, MPIDI_OFI_GET_REQ,
                                &am_hdr, sizeof(am_hdr), MPIDI_WIN(win, am_vci),
                                MPIDI_WIN_TARGET_VCI(win, target_rank));
}

/* origin side - issue AM req */
int MPIDI_OFI_mirror_get(void *origin_addr, MPI_Aint origin_count, MPI_Datatype origin_datatype,
                         int target_rank, MPI_Aint target_disp, MPI_Aint target_count,
                         MPI_Datatype target_datatype, MPIR_Win * win)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_FUNC_ENTER;

    /* query target datatype */
    int is_contig;
    MPIR_Datatype_is_contig(target_datatype, &is_contig);

    MPI_Aint data_sz;
    MPIR_Datatype_get_size_macro(origin_datatype, data_sz);
    data_sz *= origin_count;

    MPI_Aint origin_true_lb, target_true_lb;
    MPIR_Datatype_get_true_lb(target_datatype, &target_true_lb);
    MPIR_Datatype_get_true_lb(origin_datatype, &origin_true_lb);

    int vci = MPIDI_WIN(win, am_vci);

    /* fill origin context */
    struct MPIDI_OFI_mirror_get *origin_context;
    origin_context = MPL_malloc(sizeof(struct MPIDI_OFI_mirror_get), MPL_MEM_OTHER);
    MPIR_ERR_CHKANDJUMP((origin_context == NULL), mpi_errno, MPI_ERR_OTHER, "**nomem");

    origin_context->win = win;
    origin_context->target_rank = target_rank;
    origin_context->data_sz = data_sz;
    origin_context->origin_addr = (char *) origin_addr + origin_true_lb;
    origin_context->target_offset = target_disp * win->disp_unit + target_true_lb;

    /* allocate a request, used for reuse the code from ofi_rndv_read. */
    MPIR_Request *req;
    MPIDI_OFI_REQUEST_CREATE(req, MPIR_REQUEST_KIND__RMA, vci);
    if (1) {
        MPIDI_CH4_REQUEST_FREE(req);
    }
    origin_context->req = req;

    origin_context->next = NULL;

    /* not an MPIDIG AM op: traffic control accounts mirror gets itself */
    MPIDIG_win_cmpl_cnts_incr_noam(win, target_rank, NULL);

    mst_init();
    if (mst_on) {
        mst.org_pending++;
        MST_MAX(mst.org_pending_max, mst.org_pending);
    }

    /* keep at most MPIR_CVAR_OFI_WIN_MIRROR_MAX_INFLY in flight; the rest wait in a FIFO
     * and go out from rdmaread_completion */
    MPID_THREAD_CS_ENTER(VCI, MPIDI_VCI_LOCK(vci));
    origin_context->tc_slot = MPIDI_OFI_tc_mirror_issue(win, target_rank);
    if (MPIDI_OFI_WIN(win).mirror_infly < MPIR_CVAR_OFI_WIN_MIRROR_MAX_INFLY ||
        MPIR_CVAR_OFI_WIN_MIRROR_MAX_INFLY <= 0) {
        mpi_errno = mirror_get_send(origin_context);
    } else {
        if (MPIDI_OFI_WIN(win).mirror_pending_tail) {
            MPIDI_OFI_WIN(win).mirror_pending_tail->next = origin_context;
        } else {
            MPIDI_OFI_WIN(win).mirror_pending_head = origin_context;
        }
        MPIDI_OFI_WIN(win).mirror_pending_tail = origin_context;
    }
    MPID_THREAD_CS_EXIT(VCI, MPIDI_VCI_LOCK(vci));
    MPIR_ERR_CHECK(mpi_errno);

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

struct target_mirror_copy {
    MPIR_Win *win;
    int origin_rank;
    void *origin_context;
    int vci_origin;
    int vci_target;
    MPIR_gpu_req async_req;
    double t_arrive;            /* TEST-ONLY */
};

static int target_mirror_copy_poll(MPIDI_OFI_async_t * thing);

/* target side - AM callback */
int MPIDI_OFI_get_handler(void *am_hdr, void *data, MPI_Aint in_data_sz,
                          uint32_t attr, MPIR_Request ** req)
{
    int mpi_errno = MPI_SUCCESS;
    MPIR_FUNC_ENTER;

    struct get_hdr *msg_hdr = am_hdr;

    MPIR_Win *win;
    win = (MPIR_Win *) MPIDIU_map_lookup(MPIDI_global.win_map, msg_hdr->win_id);
    MPIR_Assert(win);

    void *mirror_buf = MPIDI_OFI_WIN(win).mirror_buf;
    void *mirror_attr = &(MPIDI_OFI_WIN(win).mirror_attr);
    void *base_buf = win->base;
    void *base_attr = &(MPIDI_OFI_WIN(win).base_attr);

    mst_init();
    MPIDI_OFI_MTR_CNT(MTR_C_ARRIVE);
    mw_tgt_recv++;
    mw_arr(win);
    mw_a_recv[msg_hdr->origin_rank]++;
    double t_arrive = mst_on ? mst_now() : 0;
    if (mst_copy_mode != 0) {
        /* TEST-ONLY: blocking copy (or none), ack right away */
        if (mst_copy_mode == 1) {
            mpi_errno = MPIR_Localcopy_gpu(base_buf, msg_hdr->data_sz, MPIR_BYTE_INTERNAL,
                                           msg_hdr->target_offset, base_attr,
                                           mirror_buf, msg_hdr->data_sz, MPIR_BYTE_INTERNAL,
                                           msg_hdr->target_offset, mirror_attr,
                                           MPL_GPU_ENGINE_TYPE_LAST, true);
            MPIR_ERR_CHECK(mpi_errno);
        }
        struct getack_hdr0 {
            void *origin_context;
        } ack;
        ack.origin_context = msg_hdr->origin_context;
        mpi_errno = MPIDI_NM_am_send_hdr(msg_hdr->origin_rank, win->comm_ptr, MPIDI_OFI_GET_ACK,
                                         &ack, sizeof(ack), MPIDIG_AM_ATTR_DST_VCI(attr),
                                         MPIDIG_AM_ATTR_SRC_VCI(attr));
        MPIR_ERR_CHECK(mpi_errno);
        if (mst_on) {
            double d = mst_now() - t_arrive;
            mst.n_req++;
            mst.t_target_sum += d;
            MST_MAX(mst.t_target_max, d);
        }
        goto fn_exit;
    }

    /* async localcopy. Medium copies go on the in-order engine and its head-polled queue: a hot
     * target has many of them pending, and polling each one costs ~1 us while unfinished. Large
     * copies take their own entry on another engine, so they don't wait behind each other or
     * hold up the in-order queue. */
    MPIR_gpu_req async_req;
    int engine_type = MPIDI_OFI_gpu_get_send_engine_type();
    bool inorder = (engine_type != MPL_GPU_ENGINE_TYPE_LAST &&
                    msg_hdr->data_sz < MPIR_CVAR_CH4_OFI_MIRROR_INORDER_MAX_SIZE);
    if (inorder) {
        engine_type = MPL_GPU_ENGINE_TYPE_IN_ORDER;
    }
    mpi_errno = MPIR_Ilocalcopy_gpu(base_buf, msg_hdr->data_sz, MPIR_BYTE_INTERNAL,
                                    msg_hdr->target_offset, base_attr,
                                    mirror_buf, msg_hdr->data_sz, MPIR_BYTE_INTERNAL,
                                    msg_hdr->target_offset, mirror_attr,
                                    engine_type, 1, &async_req);
    MPIR_ERR_CHECK(mpi_errno);

    /* add async things */
    struct target_mirror_copy *p = MPL_malloc(sizeof(struct target_mirror_copy), MPL_MEM_OTHER);
    p->win = win;
    p->origin_rank = msg_hdr->origin_rank;
    p->origin_context = msg_hdr->origin_context;
    p->vci_origin = MPIDIG_AM_ATTR_SRC_VCI(attr);
    p->vci_target = MPIDIG_AM_ATTR_DST_VCI(attr);
    p->async_req = async_req;
    p->t_arrive = t_arrive;
    mst.tgt_pending++;
    MST_MAX(mst.tgt_pending_max, mst.tgt_pending);
    if (MPIDI_OFI_mtr_on)
        mtr_max(0, mst.tgt_pending);
    mst_watch_win = win;

    /* AM handlers run under the lock of the target vci */
    if (inorder) {
        mpi_errno = MPIDI_OFI_async_inorder_add(p->vci_target, target_mirror_copy_poll, p);
    } else {
        mpi_errno = MPIDI_OFI_async_add(p->vci_target, target_mirror_copy_poll, p);
    }
    MPIR_ERR_CHECK(mpi_errno);

  fn_exit:
    MPIR_FUNC_EXIT;
    return mpi_errno;
  fn_fail:
    goto fn_exit;
}

struct getack_hdr {
    void *origin_context;
};

/* target side - async callback, polled in netmod progress under the vci_target lock */
static int target_mirror_copy_poll(MPIDI_OFI_async_t * thing)
{
    struct target_mirror_copy *p = MPIDI_OFI_async_get_state(thing);
    int is_done = 0;
    MPIR_async_test(&p->async_req, &is_done);

    if (is_done) {
        /* send get_ack */
        struct getack_hdr am_hdr;
        am_hdr.origin_context = p->origin_context;

        int rc = MPIDI_NM_am_send_hdr(p->origin_rank, p->win->comm_ptr, MPIDI_OFI_GET_ACK,
                                      &am_hdr, sizeof(am_hdr), p->vci_target, p->vci_origin);
        MPIR_Assertp(rc == MPI_SUCCESS);

        mw_tgt_ack++;
        MPIDI_OFI_MTR_CNT(MTR_C_ACKSENT);
        ps_pass_done++;
        mw_a_acksent[p->origin_rank]++;
        mst.tgt_pending--;
        mst_last_activity = mst_now();
        if (mst_on) {
            double d = mst_now() - p->t_arrive;
            mst.n_req++;
            mst.t_target_sum += d;
            MST_MAX(mst.t_target_max, d);
        }
        MPL_free(p);

        return MPIX_ASYNC_DONE;
    }

    return MPIX_ASYNC_NOPROGRESS;
}

struct read_req {
    char pad[MPIDI_REQUEST_HDR_SIZE];
    struct fi_context context[MPIDI_OFI_CONTEXT_STRUCTS];
    int event_id;
    struct MPIDI_OFI_mirror_get *origin_context;
};

static int rdmaread_completion(void *context);

/* origin side - AM callback */
int MPIDI_OFI_getack_handler(void *am_hdr, void *data, MPI_Aint in_data_sz,
                             uint32_t attr, MPIR_Request ** req)
{
    int mpi_errno = MPI_SUCCESS;

    struct getack_hdr *msg_hdr = am_hdr;
    struct MPIDI_OFI_mirror_get *origin_context = msg_hdr->origin_context;
    MPIR_Win *win = origin_context->win;
    int target_rank = origin_context->target_rank;
    MPI_Aint target_offset = origin_context->target_offset;

    mw_acked++;
    MPIDI_OFI_MTR_CNT(MTR_C_ACKRECV);
    mw_a_acked[target_rank]++;
    if (mst_on) {
        origin_context->t_ack = mst_now();
        double d = origin_context->t_ack - origin_context->t_send;
        mst.t_ack_sum += d;
        MST_MAX(mst.t_ack_max, d);
    }

    MPIDI_OFI_rndvread_t *p = &MPIDI_OFI_AMREQ_READ(origin_context->req);
    p->buf = origin_context->origin_addr;
    p->count = origin_context->data_sz;
    p->datatype = MPIR_BYTE_INTERNAL;

    MPIR_GPU_query_pointer_attr(p->buf, &p->attr);
    p->need_pack = MPL_gpu_attr_is_dev(&p->attr);
    if (!p->need_pack) {
        p->u.recv.u.data = (void *) p->buf;
    }

    p->data_sz = p->remote_data_sz = origin_context->data_sz;
    p->vci_local = MPIDI_WIN(win, am_vci);
    p->vci_remote = MPIDI_WIN_TARGET_VCI(win, target_rank);
    p->av = MPIDIU_win_rank_to_av(win, target_rank, MPIDI_WIN(win, winattr));

    MPIDI_OFI_win_mirrorinfo_t *mirror = &MPIDI_OFI_WIN(win).mirrors[target_rank];
    p->num_nics = 1;
    if (MPIDI_OFI_ENABLE_MR_VIRT_ADDRESS) {
        p->u.recv.remote_base = mirror->base + target_offset;
    } else {
        p->u.recv.remote_base = target_offset;
    }
    p->u.recv.rkeys = &p->u.recv.rkey0;
    p->u.recv.rkey0 = mirror->mr_key;
    p->u.recv.cmpl_cb = rdmaread_completion;
    p->u.recv.context = origin_context;

    mpi_errno = MPIDI_OFI_rdmaread_start(origin_context->req, p->remote_data_sz);

    return mpi_errno;
}

static int rdmaread_completion(void *context)
{
    struct MPIDI_OFI_mirror_get *origin_context = context;

    MPIR_Win *win = origin_context->win;
    int target_rank = origin_context->target_rank;

    MPIDIG_win_cmpl_cnts_decr(win, target_rank);
    MPIDI_OFI_tc_mirror_done(win, origin_context->tc_slot);
    /* runs in progress under the am_vci lock: free the slot, send the next waiting get */
    MPIDI_OFI_WIN(win).mirror_infly--;
    MPIDI_OFI_MTR_CNT(MTR_C_READDONE);
    mw_done++;
    mst_last_activity = mst_now();
    struct MPIDI_OFI_mirror_get *next = MPIDI_OFI_WIN(win).mirror_pending_head;
    if (next) {
        MPIDI_OFI_WIN(win).mirror_pending_head = next->next;
        if (!next->next) {
            MPIDI_OFI_WIN(win).mirror_pending_tail = NULL;
        }
        int mpi_errno = mirror_get_send(next);
        MPIR_Assertp(mpi_errno == MPI_SUCCESS);
    }
    if (mst_on) {
        double d = mst_now() - origin_context->t_ack;
        mst.n_get++;
        mst.org_pending--;
        mst.t_read_sum += d;
        MST_MAX(mst.t_read_max, d);
    }

    MPIDI_Request_complete_fast(origin_context->req);
    MPL_free(origin_context);

    return MPI_SUCCESS;
}

void MPIDI_OFI_mirror_watch(void)
{
    MPIDI_OFI_MTR_CNT(MTR_C_PROG);
    MPIR_Win *win = mst_watch_win;
    if (!win)
        return;
    double now = mst_now();
    long pend = 0;
    for (struct MPIDI_OFI_mirror_get * c = MPIDI_OFI_WIN(win).mirror_pending_head; c; c = c->next)
        pend++;
    if (MPIDI_OFI_WIN(win).mirror_infly == 0 && pend == 0 && mst.tgt_pending == 0) {
        /* idle: report the counters once after 10 s without mirror activity */
        static int idle_reported;
        if (!idle_reported && now - mst_last_activity > 10e6) {
            idle_reported = 1;
            printf("MIRROR_IDLE rank %d sent %ld acked %ld done %ld tgt_recv %ld tgt_ack %ld\n",
                   win->comm_ptr->rank, mw_sent, mw_acked, mw_done, mw_tgt_recv, mw_tgt_ack);
            fflush(stdout);
            mw_print_arr(win->comm_ptr->rank);
        }
        return;
    }
    if (now - mst_last_activity < 3e6 || now - mst_last_report < 3e6)
        return;
    static int arr_reported;
    if (!arr_reported) {
        arr_reported = 1;
        mw_print_arr(win->comm_ptr->rank);
    }
    mst_last_report = now;
    char tcbuf[512] = "";
    MPIDI_OFI_tc_watch_print(win, tcbuf, sizeof(tcbuf));
    printf("MIRROR_WATCH rank %d idle_s %.1f infly %d backstop_pending %ld tgt_pending %ld "
           "local_cmpl %d remote_cmpl %d asyncq %ld sent %ld acked %ld done %ld tgt_recv %ld "
           "tgt_ack %ld %s\n", win->comm_ptr->rank,
           (now - mst_last_activity) * 1e-6, MPIDI_OFI_WIN(win).mirror_infly, pend,
           mst.tgt_pending, MPIR_cc_get(MPIDIG_WIN(win, local_cmpl_cnts)),
           MPIR_cc_get(MPIDIG_WIN(win, remote_cmpl_cnts)), MPIDI_OFI_async_q_len, mw_sent,
           mw_acked, mw_done, mw_tgt_recv, mw_tgt_ack, tcbuf);
    fflush(stdout);
}
