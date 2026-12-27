//! rdma_proxy's loop on the slab, GPU-free: ready, one write with immediate, both completions, trailer check, done.
const std = @import("std");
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

    pub fn run(k: *Core) u32 {
        var q: u64 = 1;
        var idle_since: u64 = 0;
        var tx_acked: u64 = 0;
        var last_tx_dev: u64 = 0;
        var recv_pending: usize = 0;
        const tx_window: u64 = @max(@as(u64, 1), @min(@as(u64, k.nslot) -| 1, 16));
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
                if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                    tcp_proxy.deviceGaveUp(k.shared, k.rank, q, k.nslot, "waiting for its GPU to stage gather");
                    return k.fail(2);
                }
                // While waiting for the GPU, opportunistically drain pending TX ACKs and replenish RX WRs.
                if (tx_acked + 1 < q) {
                    const dr = k.drainSend(q - 1, 0, 0, 0, &wc_tx, &tx_acked);
                    if (dr != 0) return dr;
                }
                if (recv_pending > 0) {
                    k.nic.postRecvBatch(recv_pending) catch {
                        if (k.stop.load(.acquire) != 0) return 0;
                        return k.fail(5);
                    };
                    recv_pending = 0;
                }
                tcp_proxy.idleWait(&idle_since);
                continue;
            }
            idle_since = 0;
            const bytes: u64 = k.shared.slot[slot].bytes;
            const site: u32 = @truncate(k.shared.slot[slot].site);
            const direct_dev: u64 = k.shared.slot[slot].pad[0];
            const base: usize = slot * @as(usize, @intCast(k.slot_bytes));
            const t0: u64 = if (k.warn_ns > 0) wire.monotonicNs() else 0;
            // Ensure previous send on the same buffer or window-tail slot has completed TX DMA before reuse.
            if (tx_acked + 1 < q) {
                const need_ack: u64 = if (direct_dev != 0 and direct_dev == last_tx_dev)
                    q - 1
                else if (q - 1 - tx_acked >= tx_window)
                    q - tx_window
                else
                    0;
                if (need_ack > tx_acked) {
                    const dr = k.drainSend(q - 1, site, bytes, t0, &wc_tx, &tx_acked);
                    if (dr != 0) return dr;
                    if (need_ack > tx_acked) {
                        const tx_out = k.waitSend(need_ack, site, bytes, t0, &wc_tx, &tx_acked);
                        if (tx_out != 0) return tx_out;
                        if (k.stop.load(.acquire) != 0) return 0;
                    }
                }
            }
            var expect_rx_len: usize = undefined;
            var rx_tr_off: usize = undefined;
            if (direct_dev != 0) {
                if (k.rx_dev_base == 0 or direct_dev < k.rx_dev_base) {
                    std.log.warn("collectives: rank {d} proxy: gather {d} invalid direct addr 0x{x} (rx_dev_base 0x{x})", .{ k.rank, q, direct_dev, k.rx_dev_base });
                    return k.fail(3);
                }
                const dir_off: u64 = direct_dev - k.rx_dev_base;
                const slot_region: u64 = @as(u64, k.nslot) * k.slot_bytes;
                if (dir_off < slot_region or dir_off + bytes > k.rx.len) {
                    std.log.warn("collectives: rank {d} proxy: gather {d} direct range [{d}..{d}) outside direct region [{d}..{d})", .{ k.rank, q, dir_off, dir_off + bytes, slot_region, k.rx.len });
                    return k.fail(3);
                }
                const tr: *nic.Trailer = @ptrCast(@alignCast(k.tx[base..].ptr));
                tr.* = .{ .magic = nic.trailer_magic, .epoch = k.epoch, .q = q, .bytes = bytes, .site = site, .rank = k.rank };
                const off_usize: usize = @intCast(dir_off);
                const bytes_usize: usize = @intCast(bytes);
                k.nic.postWriteDirect(
                    k.rx[off_usize..][0..bytes_usize],
                    k.peer_rx + dir_off,
                    k.tx[base..][0..nic.trailer_bytes],
                    k.peer_rx + base,
                    k.peer_rkey,
                    q,
                ) catch {
                    k.logExchange(q, site, bytes, t0, "ibv_post_send (direct) failed");
                    return k.fail(5);
                };
                expect_rx_len = nic.trailer_bytes;
                rx_tr_off = base;
            } else {
                if (nic.wireLen(bytes) > k.slot_bytes) {
                    std.log.warn("collectives: rank {d} proxy: gather {d} says {d} bytes, more than a slot carries ({d})", .{ k.rank, q, bytes, nic.capacity(k.slot_bytes) });
                    return k.fail(3);
                }
                const at: usize = @intCast(nic.trailerAt(bytes));
                const tr: *nic.Trailer = @ptrCast(@alignCast(k.tx[base + at ..].ptr));
                tr.* = .{ .magic = nic.trailer_magic, .epoch = k.epoch, .q = q, .bytes = bytes, .site = site, .rank = k.rank };
                const len: usize = @intCast(nic.wireLen(bytes));
                k.nic.postWrite(k.tx[base..][0..len], k.peer_rx + base, k.peer_rkey, q) catch {
                    k.logExchange(q, site, bytes, t0, "ibv_post_send failed");
                    return k.fail(5);
                };
                expect_rx_len = len;
                rx_tr_off = base + at;
            }
            last_tx_dev = direct_dev;
            // Wait for peer's RX completion first (polling ONLY cq_recv on the hot path; cq_send is
            // checked periodically for dead-peer errors), verify trailer and publish `done = q` IMMEDIATELY
            // so the GPU wakes up before batched RQ replenishment or non-blocking TX ACK draining.
            const rx_outcome = k.waitRecv(q, site, bytes, expect_rx_len, t0, &wc, &wc_tx, &tx_acked);
            if (rx_outcome != 0) return rx_outcome;
            if (k.stop.load(.acquire) != 0) return 0;
            const got: *const nic.Trailer = @ptrCast(@alignCast(k.rx[rx_tr_off..].ptr));
            if (got.magic != nic.trailer_magic or !std.mem.eql(u8, &got.epoch, &k.epoch) or got.q != q or got.bytes != bytes or got.site != site or got.rank != 1 - k.rank) {
                std.log.warn("collectives: rank {d} proxy trailer mismatch at gather {d}: this rank's site {d}/{d} bytes {d}, the peer's (rank {d}) gather {d} site {d}/{d} bytes {d}{s}", .{
                    k.rank, q, site >> 16, site & 0xffff, bytes, got.rank, got.q, got.site >> 16, got.site & 0xffff, got.bytes,
                    if (got.magic != nic.trailer_magic or !std.mem.eql(u8, &got.epoch, &k.epoch)) "; magic or epoch differs" else "",
                });
                return k.fail(3);
            }
            @atomicStore(u64, &k.shared.slot[slot].done, q, .release);
            _ = k.exchanged.fetchAdd(1, .monotonic);
            if (k.warn_ns > 0 and wire.monotonicNs() -| t0 > k.warn_ns) k.logExchange(q, site, bytes, t0, "done (this rank's coll.collect waited for it)");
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
                    k.logExchange(q, site, bytes, t0, "no write from the peer within the progress deadline (Timeout)");
                    return k.fail(2);
                }
                if (k.peer_fd >= 0 and spins % 4096 == 0 and peerGone(k.peer_fd)) {
                    k.logExchange(q, site, bytes, t0, "the peer closed its control socket (PeerLost)");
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
                    k.logExchange(target_q, site, bytes, t0, "no send completion within the progress deadline (Timeout)");
                    return k.fail(2);
                }
                if (k.peer_fd >= 0 and spins % 4096 == 0 and peerGone(k.peer_fd)) {
                    k.logExchange(target_q, site, bytes, t0, "the peer closed its control socket (PeerLost)");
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
