#ifndef FAKEGPU_FABRIC_H
#define FAKEGPU_FABRIC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FG_FAB_MAGIC 0x47505553494d4642ULL

#define FG_FAB_OK            0
#define FG_FAB_ETIMEDOUT     1
#define FG_FAB_EINVAL        2
#define FG_FAB_ESIZE         3
#define FG_FAB_EPEERDEAD     4
#define FG_FAB_ESTALE        5
#define FG_FAB_ENOMEM        6
#define FG_FAB_EIO           8
#define FG_FAB_ELOSS         9
#define FG_FAB_EBUSY         7

#define FG_FAB_MAX_PAYLOAD   (1 << 20)   /* 1 MiB */
#define FG_FAB_MAX_LINKS     256

typedef struct fg_fab fg_fab_t;

/* Attach to (or create) the named segment for run_id.
 * epoch: caller's epoch; a pre-existing segment with a different epoch is
 *        rejected with FG_FAB_ESTALE instead of being reused.
 * timeout_ns: deadline for message/barrier waits inside this handle
 *             (0 -> 1s default). The attach wait itself uses a separate,
 *             longer deadline (GPUSIM_ATTACH_TIMEOUT_NS, default 5s, never
 *             below timeout_ns) because the creator must materialize the
 *             whole segment before state==1 becomes visible.
 * Returns NULL on failure and sets *err. */
fg_fab_t *fg_fab_attach(const char *run_id, uint64_t epoch, int rank, int nranks,
                        uint64_t timeout_ns, int *err);

int  fg_fab_barrier(fg_fab_t *f);

/* Initialize the per-link busy_until calendar for `n_links` links (all zeroed).
   Must be called by the creator before transfers that use link_id>=0. */
int  fg_fab_links_init(fg_fab_t *f, int n_links);

/* send exactly n bytes (n <= FG_FAB_MAX_PAYLOAD) to peer. */
int  fg_fab_send(fg_fab_t *f, int peer, const void *buf, size_t n);

/* receive exactly n bytes from `from`; n must match the sent length. */
int  fg_fab_recv(fg_fab_t *f, int from, void *buf, size_t n);

/* receive up to cap bytes; accepts any message with len <= cap and reports
   actual bytes received in *got. */
int  fg_fab_recv_max(fg_fab_t *f, int from, void *buf, size_t cap, size_t *got);

/* Decider variants: same contracts, plus (slot, seq) of the fabric slot that
   carried the payload and the sender's global consumed_seq witness. */
int  fg_fab_send_x(fg_fab_t *f, int peer, const void *buf, size_t n,
                   int *slot_out, unsigned *seq_out);
int  fg_fab_send_reg(fg_fab_t *f, int peer, size_t reg_offset, size_t n,
                     int *slot_out, unsigned *seq_out);
size_t fg_fab_reg_mr(fg_fab_t *f, const void *buf, size_t size);
int  fg_fab_recv_max_ex(fg_fab_t *f, int from, void *buf, size_t cap, size_t *got,
                        int *slot_out, unsigned *seq_out, unsigned *consumed_out);

/* Tag-aware paths (gpu-sim-ast).  A request only ever consumes a message that
   carries its own tag; want_tag < 0 means "any tag" (legacy behaviour).  NCCL
   distinguishes concurrent message streams by tag, so delivering whichever
   message happens to be next hands a piece to a request that belongs to a
   different stream. */
int  fg_fab_recv_tag_ex(fg_fab_t *f, int from, void *buf, size_t cap, int want_tag,
                        size_t *got, int *slot_out, unsigned *seq_out, unsigned *consumed_out);
int  fg_fab_send_tag(fg_fab_t *f, int peer, const void *buf, size_t n, int msg_tag);
int  fg_fab_send_id(fg_fab_t *f, int peer, const void *buf, size_t n, int msg_tag, int msg_chan,
                    int *slot_out, unsigned *seq_out);
int  fg_fab_recv_id_ex(fg_fab_t *f, int from, void *buf, size_t cap, int want_tag, int want_chan,
                       size_t *got, int *slot_out, unsigned *seq_out, unsigned *consumed_out);

/* query fault-injection counters (for invariant tests) */
uint64_t fg_fab_success_count(fg_fab_t *f);
uint64_t fg_fab_attempt_count(fg_fab_t *f);

/* apply a link's bw/latency/jitter/loss/partition/timeout to nbytes.

   bw_gbs is the link's EFFECTIVE PER-DIRECTION rate in GB/s - the same number
   epic_cluster.topology.emit writes as `eff_bw_gbps` and fakegpu_nccl.c prices
   with (bidirectional links already halved, shared_group already divided).
   The name says GB/s because the previous `bw_gbps` said Gbit/s by its
   spelling, by fakegpu_fabric.c's formula, and nothing else agreed: with
   specs/h100_rack.json's 900 the model priced 450 GB/s, this enforcer acted at
   900 Gbit/s = 112.5 GB/s, and the 8x gap was invisible because no test ever
   compared the two (gpu-sim-3v6d.1).

   loss_ppm: per-transfer drop probability (ppm). partition_after: number of
   successful transfers before the link partitions (0 = never). timeout_ns:
   hard deadline. timeout_us: per-transfer deadline (0 = none). Returns
   FG_FAB_OK on success, FG_FAB_ELOSS on loss, FG_FAB_ETIMEDOUT on
   partition/timeout, FG_FAB_EPEERDEAD on peer death. */
/* ABI: fg_fab_transfer keeps its original arity -- ctypes callers (and the
 * contention tests) bind 10 arguments, and adding one silently passed garbage
 * as the pointer, which segfaulted the suite. The start-reporting variant is a
 * separate symbol so existing callers are untouched. */
int  fg_fab_transfer(fg_fab_t *f, int dir, size_t nbytes, double bw_gbs,
                     double latency_us, double jitter_us, int loss_ppm,
                     uint64_t partition_after, double timeout_us, int link_id);
int  fg_fab_transfer_ex(fg_fab_t *f, int dir, size_t nbytes, double bw_gbs,
                        double latency_us, double jitter_us, int loss_ppm,
                        uint64_t partition_after, double timeout_us, int link_id,
                        uint64_t *start_out);

void fg_fab_reset_calendar(fg_fab_t *f);
void fg_fab_reset_first_start(fg_fab_t *f);
int fg_fab_is_creator(fg_fab_t *f);
uint64_t fg_fab_first_start(fg_fab_t *f);
uint64_t fg_fab_now_ns(void);
uint64_t fg_fab_link_last_start(fg_fab_t *f, int link_id); /* racy: prefer start_out */  /* monotonic ns, same clock as the calendar */
uint64_t fg_fab_link_busy(fg_fab_t *f, int link);
void fg_fab_detach(fg_fab_t *f);

/* remove the segment (call after all ranks detached). */
void fg_fab_unlink(const char *run_id);

/* ga1b: the segment name this handle resolved, with its leading slash ("/gpusim-<id>-<owner>").
   Every name this repo creates ends in "-<owner pid>" -- spelled in the run id when the launcher
   does, otherwise appended from $GPUSIM_OWNER_PID, the launcher's pid (the parent every rank
   shares), or self pid for an orphan. A test must read the name from here rather than hand-writing
   "gpusim-<id>-<pid>": a hand-written name tests the test, not the producer. */
const char *fg_fab_name(const fg_fab_t *f);

/* The name this run id resolves to, for a caller that must open it before/without a handle.
   Asks the fabric rather than re-deriving the rule (gpu-sim-ga1b). */
const char *fg_fab_resolve_name(const char *run_id);

/* introspection */
int  fg_fab_nranks(const fg_fab_t *f);
int  fg_fab_rank(const fg_fab_t *f);
const char *fg_fab_errstr(int err);

#ifdef __cplusplus
}
#endif

#endif /* FAKEGPU_FABRIC_H */