//! rdma_proxy's loop on the slab, GPU-free: ready, one write with immediate, both completions, trailer check, done.
const std = @import("std");
const coll = @import("coll.zig");
const nic = @import("rdma_nic.zig");
const wire = @import("tcp_wire.zig");
const tcp_proxy = @import("tcp_proxy.zig");

const c = std.c;
const vabi = nic.vabi;
pub const Shared = tcp_proxy.Shared;

/// run returns a failure code (0 clean stop, 1 PeerLost, 2 Timeout, 3 Mismatch, 5 verbs) after raising the abort word.
pub const Core = struct {
    shared: *Shared,
    tx: []u8, // nslot * slot_bytes
    rx: []u8, // nslot * slot_bytes (+ optional direct region)
    rx_dev_base: u64 = 0, // device address of rx.ptr for direct zero-copy gathers (0: disabled)
    direct_count: u32 = 0, // number of standard direct_bufs slots (0: none)
    direct_bytes: u64 = 0, // byte size of each standard direct_bufs slot (regions past direct_count*direct_bytes are direct_extra)
    nslot: u32,
    slot_bytes: u64,
    nic: *nic.Nic,
    peer_rx: u64,
    peer_rkey: u32,
    epoch: [16]u8,
    stop: *std.atomic.Value(u32),
    exchanged: *std.atomic.Value(u64),
    /// no completion for this long after a write was posted: Timeout
    progress_ns: u64 = 2 * std.time.ns_per_s,
    /// a connected socket to the peer to peek at while waiting (-1: none): its end of stream is PeerLost at once
    peer_fd: c.fd_t = -1,
    /// for the log lines: this rank, and an exchange longer than this is logged (0: never)
    rank: u32 = 0,
    warn_ns: u64 = 0,
    /// diagnostics: completions seen
    sends: u64 = 0,
    recvs: u64 = 0,

    /// Gathers >= 1 MiB (prefill/Engram bulk transfers) already saturate both 40G USB4 rails; drain the previous TX
    /// before posting so back-to-back 80 MiB gathers never exhaust the driver's TX staging pool or trigger retransmits.
    /// All decode/draft gathers (<= 320 KiB) stay on the non-blocking pipelined cq_send fast path.
    pub const bulk_sync_bytes: u64 = 1 << 20;

    pub const DirectUse = struct { lo: u64 = 0, hi: u64 = 0, q: u64 = 0 };

    /// Minimum `tx_acked` required before posting gather `q`:
    /// - Wait for `q - 1` when either this or the previous gather is bulk (>= bulk_sync_bytes).
    /// - Wait for any earlier unacked direct gather whose 2-rank footprint `[lo, hi)` overlaps this gather's
    ///   (protects all 4 rotating direct buffers across variable row counts on both ranks, while allowing
    ///   disjoint sub-slots like Markov +0/+4096 to pipeline without false stalls).
    /// - Otherwise enforce the sliding TX pipeline window (`tx_window`).
    pub fn needTxAck(q: u64, tx_acked: u64, tx_window: u64, bytes: u64, last_tx_bytes: u64, direct_lo: u64, direct_hi: u64, direct_hist: []const DirectUse) u64 {
        if (tx_acked + 1 >= q) return 0;
        if (bytes >= bulk_sync_bytes or last_tx_bytes >= bulk_sync_bytes) return q - 1;
        var need: u64 = if (q - 1 - tx_acked >= tx_window) q - tx_window else 0;
        if (direct_hi > direct_lo) {
            for (direct_hist) |h| {
                if (h.hi > h.lo and h.lo < direct_hi and direct_lo < h.hi and h.q > tx_acked and h.q > need) need = h.q;
            }
        }
        return need;
    }

    pub fn run(k: *Core) u32 {
        var q: u64 = 1;
        var idle_since: u64 = 0;
        var idle_spins: u32 = 0;
        var sleeping = false;
        var tx_acked: u64 = 0;
        var last_tx_bytes: u64 = 0;
        var direct_hist: [16]DirectUse = @splat(.{});
        var recv_pending: usize = 0;
        const staged_tx_window: u64 = @max(@as(u64, 1), @min(@as(u64, k.nslot), 16));
        const direct_tx_window: u64 = 16;
        // one completion per poll on cq_recv: peer's write of q + 1 belongs to the next turn
        var wc: [1]vabi.Wc = undefined;
        var wc_tx: [16]vabi.Wc = undefined;
        while (k.stop.load(.acquire) == 0) {
            const slot: usize = @intCast(q % k.nslot);
            const r = @atomicLoad(u64, &k.shared.slot[slot].ready, .acquire);
            if (r != q) {
                if (r > q) { // a generation ahead of the one expected: stale or duplicated
                    std.log.warn("collectives: rank {d} proxy expected gather {d} in slot {d} and found gather {d}", .{ k.rank, q, slot, r });
                    return k.fail(3);
                }
                idle_spins +%= 1;
                // Keep the hot GPU-wait poll loop tight (~5 ns/iter): check abort, cq_send, and clock_gettime periodically.
                if (!sleeping and (idle_spins & 63) != 0) {
                    if (tx_acked + 1 < q and (idle_spins & 15) == 0) {
                        const dr = k.drainSend(q - 1, 0, 0, 0, &wc_tx, &tx_acked);
                        if (dr != 0) return dr;
                    }
                    std.atomic.spinLoopHint();
                    continue;
                }
                if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                    tcp_proxy.deviceGaveUp(k.shared, k.rank, q, k.nslot, "waiting for its GPU to stage gather");
                    return k.fail(2);
                }
                // While waiting for the GPU, opportunistically drain pending TX ACKs.
                if (tx_acked + 1 < q) {
                    const dr = k.drainSend(q - 1, 0, 0, 0, &wc_tx, &tx_acked);
                    if (dr != 0) return dr;
                }
                // Preserve 16-WR RQ batching during active decode (recv_depth=256 leaves >=240 pre-posted);
                // flush partial remainders only once entering sleep.
                const was_sleeping = sleeping;
                sleeping = tcp_proxy.idleWait(&idle_since);
                if (recv_pending >= 16 or (sleeping and !was_sleeping and recv_pending > 0)) {
                    k.nic.postRecvBatch(recv_pending) catch {
                        if (k.stop.load(.acquire) != 0) return 0;
                        return k.fail(5);
                    };
                    recv_pending = 0;
                }
                continue;
            }
            idle_since = 0;
            idle_spins = 0;
            sleeping = false;
            const bytes: u64 = k.shared.slot[slot].bytes;
            const site: u32 = @truncate(k.shared.slot[slot].site);
            const direct_dev: u64 = k.shared.slot[slot].pad[0];
            const base: usize = slot * @as(usize, @intCast(k.slot_bytes));
            // Sample monotonicNs up front only when slow-exchange warnings are enabled; fast path samples lazily on wait.
            const t0: u64 = if (k.warn_ns != 0) wire.monotonicNs() else 0;
            const is_direct = direct_dev != 0;
            var dir_off: u64 = 0;
            var direct_lo: u64 = 0;
            var direct_hi: u64 = 0;
            var is_direct_extra = false;
            if (is_direct) {
                if (k.rx_dev_base == 0 or direct_dev < k.rx_dev_base) {
                    std.log.warn("collectives: rank {d} proxy: gather {d} invalid direct addr 0x{x} (rx_dev_base 0x{x})", .{ k.rank, q, direct_dev, k.rx_dev_base });
                    return k.fail(3);
                }
                dir_off = direct_dev - k.rx_dev_base;
                const slot_region: u64 = @as(u64, k.nslot) * k.slot_bytes;
                const rank_off: u64 = @as(u64, k.rank) * bytes;
                if (dir_off < slot_region + rank_off) {
                    std.log.warn("collectives: rank {d} proxy: gather {d} direct addr offset {d} below direct region {d} (rank {d}, bytes {d})", .{ k.rank, q, dir_off, slot_region, k.rank, bytes });
                    return k.fail(3);
                }
                direct_lo = dir_off - rank_off;
                direct_hi = direct_lo + 2 * bytes;
                if (direct_hi > k.rx.len) {
                    std.log.warn("collectives: rank {d} proxy: gather {d} direct range [{d}..{d}) outside direct region [{d}..{d})", .{ k.rank, q, direct_lo, direct_hi, slot_region, k.rx.len });
                    return k.fail(3);
                }
                const std_end: u64 = slot_region + @as(u64, k.direct_count) * k.direct_bytes;
                is_direct_extra = k.direct_bytes > 0 and direct_lo >= std_end;
            }
            // Ensure previous bulk TX, overlapping direct buffer, or window-tail slot has completed TX DMA before posting.
            const tx_window: u64 = if (is_direct) direct_tx_window else staged_tx_window;
            const need_ack = needTxAck(q, tx_acked, tx_window, bytes, last_tx_bytes, direct_lo, direct_hi, &direct_hist);
            if (need_ack > tx_acked) {
                const dr = k.drainSend(q - 1, site, bytes, t0, &wc_tx, &tx_acked);
                if (dr != 0) return dr;
                if (need_ack > tx_acked) {
                    const tx_out = k.waitSend(need_ack, site, bytes, t0, &wc_tx, &tx_acked);
                    if (tx_out != 0) return tx_out;
                    if (k.stop.load(.acquire) != 0) return 0;
                }
            }
            var expect_rx_len: usize = undefined;
            var rx_tr_off: usize = 0;
            if (is_direct) {
                const off_usize: usize = @intCast(dir_off);
                const bytes_usize: usize = @intCast(bytes);
                var sge_data: vabi.Sge = undefined;
                var wr_data = k.nic.initWriteDirectImmWr(
                    k.rx[off_usize..][0..bytes_usize],
                    k.peer_rx + dir_off,
                    k.peer_rkey,
                    q,
                    &sge_data,
                );
                const ps_out = k.postSendRetry(&wr_data, q, site, bytes, t0, &wc_tx, &tx_acked, "ibv_post_send (direct)");
                if (ps_out != 0) return ps_out;
                if (k.stop.load(.acquire) != 0) return 0;
                expect_rx_len = bytes_usize;
            } else {
                if (nic.wireLen(bytes) > k.slot_bytes) {
                    std.log.warn("collectives: rank {d} proxy: gather {d} says {d} bytes, more than a slot carries ({d})", .{ k.rank, q, bytes, nic.capacity(k.slot_bytes) });
                    return k.fail(3);
                }
                const at: usize = @intCast(nic.trailerAt(bytes));
                const tr: *nic.Trailer = @ptrCast(@alignCast(k.tx[base + at ..].ptr));
                tr.* = .{ .magic = nic.trailer_magic, .epoch = k.epoch, .q = q, .bytes = bytes, .site = site, .rank = k.rank };
                const len: usize = @intCast(nic.wireLen(bytes));
                var sge: vabi.Sge = undefined;
                var wr = k.nic.initWriteWr(k.tx[base..][0..len], k.peer_rx + base, k.peer_rkey, q, &sge);
                const ps_out = k.postSendRetry(&wr, q, site, bytes, t0, &wc_tx, &tx_acked, "ibv_post_send");
                if (ps_out != 0) return ps_out;
                if (k.stop.load(.acquire) != 0) return 0;
                expect_rx_len = len;
                rx_tr_off = base + at;
            }
            last_tx_bytes = bytes;
            direct_hist[@intCast(q & 15)] = .{ .lo = direct_lo, .hi = direct_hi, .q = q };
            // Wait for peer's RX completion first (polling ONLY cq_recv on the hot path; cq_send is
            // checked periodically for dead-peer errors), verify trailer (staged) and publish `done = q` IMMEDIATELY
            // so the GPU wakes up before batched RQ replenishment or non-blocking TX ACK draining.
            const rx_outcome = k.waitRecv(q, site, bytes, expect_rx_len, t0, &wc, &wc_tx, &tx_acked);
            if (rx_outcome != 0) return rx_outcome;
            if (k.stop.load(.acquire) != 0) return 0;
            if (!is_direct) {
                const got: *const nic.Trailer = @ptrCast(@alignCast(k.rx[rx_tr_off..].ptr));
                if (got.magic != nic.trailer_magic or !std.mem.eql(u8, &got.epoch, &k.epoch) or got.q != q or got.bytes != bytes or got.site != site or got.rank != 1 - k.rank) {
                    std.log.warn("collectives: rank {d} proxy trailer mismatch at gather {d}: this rank's site {d}/{d} bytes {d}, the peer's (rank {d}) gather {d} site {d}/{d} bytes {d}{s}", .{
                        k.rank, q, site >> 16, site & 0xffff, bytes, got.rank, got.q, got.site >> 16, got.site & 0xffff, got.bytes,
                        if (got.magic != nic.trailer_magic or !std.mem.eql(u8, &got.epoch, &k.epoch)) "; magic or epoch differs" else "",
                    });
                    return k.fail(3);
                }
            } else if ((is_direct_extra or
                (site >> 16) == @intFromEnum(coll.Phase.prompt_attn) or
                (site >> 16) == @intFromEnum(coll.Phase.prompt_moe)) and tx_acked < q)
            {
                // Aliased direct gathers (shared engram_direct ekg_p0/ekg_p1, or per-half shared ga==gm in prefill):
                // ensure local NIC has finished DMA-reading the send half before waking the GPU so the next kernel on
                // m.stream cannot overwrite it in flight. Disjoint decode/draft direct slices stay fully pipelined.
                const tx_out = k.waitSend(q, site, bytes, t0, &wc_tx, &tx_acked);
                if (tx_out != 0) return tx_out;
                if (k.stop.load(.acquire) != 0) return 0;
            }
            // Before waking the GPU for gather q, ensure gather q - 1's local TX DMA has completed:
            // once `done = q` is published, the GPU immediately proceeds to compute and write the alternating
            // buffer (ga/gm, Markov +0/+4096, or nslot=2 tx[(q+1)%2]) that belonged to gather q - 1.
            // Steady-state cost is 0 (q - 1's TX ACK already arrived during the previous layer; non-blocking drain).
            if (q > 1 and tx_acked < q - 1) {
                const dr_pre = k.drainSend(q - 1, site, bytes, t0, &wc_tx, &tx_acked);
                if (dr_pre != 0) return dr_pre;
                if (tx_acked < q - 1) {
                    const tx_pre = k.waitSend(q - 1, site, bytes, t0, &wc_tx, &tx_acked);
                    if (tx_pre != 0) return tx_pre;
                    if (k.stop.load(.acquire) != 0) return 0;
                }
            }
            @atomicStore(u64, &k.shared.slot[slot].done, q, .release);
            _ = k.exchanged.fetchAdd(1, .monotonic);
            if (k.warn_ns != 0 and t0 != 0) {
                const dt = wire.monotonicNs() -| t0;
                if (dt > k.warn_ns) {
                    k.logExchange(q, site, bytes, t0, "slow exchange (exceeded TF_COLL_GPU_WARN_S)");
                }
            }
            if (k.stop.load(.acquire) != 0) return 0;
            // Batch RQ replenishment every 16 gathers (recv_depth=256 keeps >= 240 pre-posted).
            recv_pending += 1;
            if (recv_pending >= 16) {
                k.nic.postRecvBatch(recv_pending) catch {
                    if (k.stop.load(.acquire) != 0) return 0;
                    k.logExchange(q, site, bytes, t0, "ibv_post_recv (batch) failed");
                    return k.fail(5);
                };
                recv_pending = 0;
            }
            // Non-blocking drain of cq_send (overlaps TX ACK arrival with GPU compute; never stalls hot path).
            if (tx_acked < q) {
                const dr = k.drainSend(q, site, bytes, t0, &wc_tx, &tx_acked);
                if (dr != 0) return dr;
            }
            q += 1;
        }
        return 0;
    }

    /// Post `first` (a 1-WR or 2-WR chain) with verbs-compliant retry from `bad_wr` on transient ENOMEM/EAGAIN
    /// (e.g. if the driver's TX staging pool is momentarily saturated by an async build worker), draining `cq_send`
    /// and respecting `stop`, `shared.abort`, `peerGone`, and `progress_ns`.
    fn postSendRetry(k: *Core, first: *vabi.SendWr, q: u64, site: u32, bytes: u64, t0: u64, wc_tx: *[16]vabi.Wc, tx_acked: *u64, label: []const u8) u32 {
        var cur: *vabi.SendWr = first;
        var bad: ?*vabi.SendWr = null;
        var rc = k.nic.postSendList(cur, &bad);
        if (rc == 0) return 0;
        const start = wire.monotonicNs();
        var retries: u32 = 0;
        while (true) {
            const err_code: c_int = if (rc > 0) rc else c._errno().*;
            const is_transient = err_code == @intFromEnum(std.posix.E.NOMEM) or err_code == @intFromEnum(std.posix.E.AGAIN);
            if (!is_transient) {
                var msg_buf: [96]u8 = undefined;
                const msg = std.fmt.bufPrint(&msg_buf, "{s} failed (errno {d})", .{ label, err_code }) catch label;
                k.logExchange(q, site, bytes, t0, msg);
                return k.fail(5);
            }
            if (bad) |b| cur = b;
            if (tx_acked.* < q) {
                const dr = k.drainSend(q, site, bytes, t0, wc_tx, tx_acked);
                if (dr != 0) return dr;
            }
            if (k.stop.load(.acquire) != 0) return 0;
            if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                tcp_proxy.deviceGaveUp(k.shared, k.rank, q, k.nslot, "posting send of gather");
                return k.fail(2);
            }
            const now = wire.monotonicNs();
            if (now -| start > k.progress_ns) {
                var msg_buf: [128]u8 = undefined;
                const msg = std.fmt.bufPrint(&msg_buf, "{s} timed out on transient errno {d} after {d} retries", .{ label, err_code, retries }) catch label;
                k.logExchange(q, site, bytes, t0, msg);
                return k.fail(2);
            }
            if (k.peer_fd >= 0 and (retries & 63) == 63 and peerGone(k.peer_fd)) {
                k.logExchange(q, site, bytes, t0, "the peer closed its control socket (PeerLost)");
                return k.fail(1);
            }
            retries +%= 1;
            if (retries < 16) {
                std.atomic.spinLoopHint();
            } else {
                var ts: c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_us };
                _ = c.nanosleep(&ts, null);
            }
            bad = null;
            rc = k.nic.postSendList(cur, &bad);
            if (rc == 0) {
                const waited_ms = (wire.monotonicNs() -| start) / std.time.ns_per_ms;
                if (retries >= 16 or waited_ms > 0) {
                    std.log.info("collectives: rank {d} rdma proxy {s} gather {d} ({d} bytes) recovered from transient errno {d} after {d} retries ({d} ms)", .{
                        k.rank, label, q, bytes, err_code, retries, waited_ms,
                    });
                }
                return 0;
            }
        }
    }

    /// Non-blocking drain of up to 16 TX completions from cq_send, advancing `tx_acked`.
    fn drainSend(k: *Core, q: u64, site: u32, bytes: u64, t0: u64, wc_tx: *[16]vabi.Wc, tx_acked: *u64) u32 {
        const ns = k.nic.poll(k.nic.cq_send, wc_tx);
        if (ns < 0) return if (k.stop.load(.acquire) != 0) 0 else k.fail(5);
        for (wc_tx[0..@intCast(ns)]) |w| {
            if (w.status != vabi.wc_success) {
                if (k.stop.load(.acquire) != 0) return 0;
                k.logExchange(q, site, bytes, t0, k.nic.statusText(w.status));
                return k.fail(nic.statusCode(w.status));
            }
            k.sends += 1;
            if (w.wr_id > tx_acked.*) tx_acked.* = w.wr_id;
        }
        return 0;
    }

    /// Wait for the peer's RX completion of gather q: poll ONLY cq_recv on the hot path, and check cq_send
    /// periodically (every 256 spins) so dead-peer RETRY_EXC / stalled-peer send completions still surface promptly.
    fn waitRecv(k: *Core, q: u64, site: u32, bytes: u64, len: usize, t0: u64, wc: *[1]vabi.Wc, wc_tx: *[16]vabi.Wc, tx_acked: *u64) u32 {
        var last: u64 = t0;
        var spins: u32 = 0;
        while (true) {
            {
                const n = k.nic.poll(k.nic.cq_recv, wc);
                if (n < 0) return if (k.stop.load(.acquire) != 0) 0 else k.fail(5);
                for (wc[0..@intCast(n)]) |w| {
                    if (w.status != vabi.wc_success) {
                        if (k.stop.load(.acquire) != 0) return 0;
                        k.logExchange(q, site, bytes, t0, k.nic.statusText(w.status));
                        return k.fail(nic.statusCode(w.status));
                    }
                    k.recvs += 1;
                    // E810/irdma: accept RECV (128) with WITH_IMM as well
                    if (!nic.isImmRecv(w.opcode, w.wc_flags) or w.imm_data != nic.immediate(q) or w.byte_len != len) {
                        std.log.warn("collectives: rank {d} proxy: the peer's write for gather {d} ({s} layer {d}, {d} bytes) carries imm {d} and {d} bytes (expected {d} and {d}); opcode {d}, wc_flags 0x{x}, status {d}", .{
                            k.rank, q, tcp_proxy.phaseName(site), site & 0xffff, bytes, std.mem.bigToNative(u32, w.imm_data), w.byte_len, @as(u32, @truncate(q)), len, w.opcode, w.wc_flags, w.status,
                        });
                        return k.fail(3);
                    }
                    return 0;
                }
            }
            spins +%= 1;
            if (spins % 256 == 0) {
                if (tx_acked.* < q) {
                    const prev = tx_acked.*;
                    const dr = k.drainSend(q, site, bytes, t0, wc_tx, tx_acked);
                    if (dr != 0) return dr;
                    if (tx_acked.* > prev) last = wire.monotonicNs();
                }
                if (k.stop.load(.acquire) != 0) return 0;
                if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                    tcp_proxy.deviceGaveUp(k.shared, k.rank, q, k.nslot, "waiting for the completions of gather");
                    return k.fail(2);
                }
                const now = wire.monotonicNs();
                if (last == 0) {
                    last = now;
                } else if (now -| last > k.progress_ns) {
                    k.logExchange(q, site, bytes, if (t0 != 0) t0 else last, "no write from the peer within the progress deadline (Timeout)");
                    return k.fail(2);
                }
                if (k.peer_fd >= 0 and spins % 4096 == 0 and peerGone(k.peer_fd)) {
                    k.logExchange(q, site, bytes, if (t0 != 0) t0 else last, "the peer closed its control socket (PeerLost)");
                    return k.fail(1);
                }
            }
            std.atomic.spinLoopHint();
        }
    }

    /// Block until `tx_acked >= target_q` (only hit when TX pipeline window fills or same direct buffer is reused back-to-back).
    fn waitSend(k: *Core, target_q: u64, site: u32, bytes: u64, t0: u64, wc_tx: *[16]vabi.Wc, tx_acked: *u64) u32 {
        var last: u64 = 0;
        var spins: u32 = 0;
        while (tx_acked.* < target_q) {
            if (k.stop.load(.acquire) != 0) return 0;
            const prev = tx_acked.*;
            const dr = k.drainSend(target_q, site, bytes, t0, wc_tx, tx_acked);
            if (dr != 0) return dr;
            if (tx_acked.* >= target_q) return 0;
            if (tx_acked.* > prev) last = wire.monotonicNs();
            if (k.stop.load(.acquire) != 0) return 0;
            if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                tcp_proxy.deviceGaveUp(k.shared, k.rank, target_q, k.nslot, "waiting for the send completion of gather");
                return k.fail(2);
            }
            spins +%= 1;
            if (spins % 256 == 0) {
                const now = wire.monotonicNs();
                if (last == 0) {
                    last = now;
                } else if (now -| last > k.progress_ns) {
                    k.logExchange(target_q, site, bytes, if (t0 != 0) t0 else last, "no send completion within the progress deadline (Timeout)");
                    return k.fail(2);
                }
                if (k.peer_fd >= 0 and spins % 4096 == 0 and peerGone(k.peer_fd)) {
                    k.logExchange(target_q, site, bytes, if (t0 != 0) t0 else last, "the peer closed its control socket (PeerLost)");
                    return k.fail(1);
                }
            }
            std.atomic.spinLoopHint();
        }
        return 0;
    }

    fn fail(k: *Core, code: u32) u32 {
        tcp_proxy.raiseAbort(k.shared);
        return code;
    }

    fn logExchange(k: *const Core, q: u64, site: u32, bytes: u64, t0: u64, outcome: []const u8) void {
        const ms = if (t0 != 0) (wire.monotonicNs() -| t0) / std.time.ns_per_ms else 0;
        std.log.warn("collectives: rank {d} rdma proxy exchange of gather {d} ({s} layer {d}, {d} bytes) after {d} ms: {s}", .{
            k.rank, q, tcp_proxy.phaseName(site), site & 0xffff, bytes, ms, outcome,
        });
    }
};

/// True when the peer's end of `fd` is closed (a read would return end of stream); data or nothing to read: alive.
fn peerGone(fd: c.fd_t) bool {
    var b: [1]u8 = undefined;
    const r = c.recv(fd, &b, 1, c.MSG.PEEK | c.MSG.DONTWAIT);
    if (r > 0) return false;
    if (r == 0) return true;
    return switch (c.errno(r)) {
        .AGAIN, .INTR => false,
        else => true,
    };
}
