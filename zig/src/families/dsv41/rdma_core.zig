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
        // one completion per poll: the peer's write of q + 1 may already be in, and that one belongs to the next turn
        var wc: [1]vabi.Wc = undefined;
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
                tcp_proxy.idleWait(&idle_since);
                continue;
            }
            idle_since = 0;
            const bytes: u64 = k.shared.slot[slot].bytes;
            const site: u32 = @truncate(k.shared.slot[slot].site);
            const direct_dev: u64 = k.shared.slot[slot].pad[0];
            const base: usize = slot * @as(usize, @intCast(k.slot_bytes));
            const t0 = wire.monotonicNs();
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
            // Wait for peer's RX completion first (polling ONLY cq_recv on the hot path; cq_send is
            // checked periodically for dead-peer errors), verify trailer and publish `done = q` IMMEDIATELY
            // so the GPU wakes up before we pay for `ibv_post_recv`, logging, or our own TX ACK drain.
            var have_send = false;
            const rx_outcome = k.waitRecv(q, site, bytes, expect_rx_len, t0, &wc, &have_send);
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
            // Replenish RQ off the critical path (recv_depth=256 keeps 255 pre-posted), then drain TX ACK.
            k.nic.postRecv() catch {
                if (k.stop.load(.acquire) != 0) return 0;
                k.logExchange(q, site, bytes, t0, "ibv_post_recv failed");
                return k.fail(5);
            };
            if (!have_send) {
                const tx_outcome = k.waitSend(q, site, bytes, t0, &wc);
                if (tx_outcome != 0) return tx_outcome;
                if (k.stop.load(.acquire) != 0) return 0;
            }
            q += 1;
        }
        return 0;
    }

    /// Wait for the peer's RX completion of gather q: poll ONLY cq_recv on the hot path, and check cq_send
    /// periodically (every 256 spins) so dead-peer RETRY_EXC / stalled-peer send completions still surface promptly.
    fn waitRecv(k: *Core, q: u64, site: u32, bytes: u64, len: usize, t0: u64, wc: *[1]vabi.Wc, have_send: *bool) u32 {
        var last = t0;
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
                if (!have_send.*) {
                    const ns = k.nic.poll(k.nic.cq_send, wc);
                    if (ns < 0) return if (k.stop.load(.acquire) != 0) 0 else k.fail(5);
                    for (wc[0..@intCast(ns)]) |w| {
                        if (w.status != vabi.wc_success) {
                            if (k.stop.load(.acquire) != 0) return 0;
                            k.logExchange(q, site, bytes, t0, k.nic.statusText(w.status));
                            return k.fail(nic.statusCode(w.status));
                        }
                        k.sends += 1;
                        if (w.wr_id == q) have_send.* = true;
                    }
                    if (ns > 0) last = wire.monotonicNs();
                }
                if (k.stop.load(.acquire) != 0) return 0;
                if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                    tcp_proxy.deviceGaveUp(k.shared, k.rank, q, k.nslot, "waiting for the completions of gather");
                    return k.fail(2);
                }
                const now = wire.monotonicNs();
                if (now -| last > k.progress_ns) {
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

    /// Drain the local TX completion of gather q after `done = q` has already been published to the GPU.
    fn waitSend(k: *Core, q: u64, site: u32, bytes: u64, t0: u64, wc: *[1]vabi.Wc) u32 {
        var last: u64 = 0;
        var spins: u32 = 0;
        while (true) {
            if (k.stop.load(.acquire) != 0) return 0;
            const n = k.nic.poll(k.nic.cq_send, wc);
            if (n < 0) return if (k.stop.load(.acquire) != 0) 0 else k.fail(5);
            for (wc[0..@intCast(n)]) |w| {
                if (w.status != vabi.wc_success) {
                    if (k.stop.load(.acquire) != 0) return 0;
                    k.logExchange(q, site, bytes, t0, k.nic.statusText(w.status));
                    return k.fail(nic.statusCode(w.status));
                }
                k.sends += 1;
                if (w.wr_id == q) return 0;
            }
            if (n > 0) last = wire.monotonicNs();
            if (k.stop.load(.acquire) != 0) return 0;
            if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                tcp_proxy.deviceGaveUp(k.shared, k.rank, q, k.nslot, "waiting for the send completion of gather");
                return k.fail(2);
            }
            spins +%= 1;
            if (spins % 256 == 0) {
                const now = wire.monotonicNs();
                if (last == 0) {
                    last = now;
                } else if (now -| last > k.progress_ns) {
                    k.logExchange(q, site, bytes, t0, "no send completion within the progress deadline (Timeout)");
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

    fn fail(k: *Core, code: u32) u32 {
        tcp_proxy.raiseAbort(k.shared);
        return code;
    }

    fn logExchange(k: *const Core, q: u64, site: u32, bytes: u64, t0: u64, outcome: []const u8) void {
        std.log.warn("collectives: rank {d} rdma proxy exchange of gather {d} ({s} layer {d}, {d} bytes) after {d} ms: {s}", .{
            k.rank, q, tcp_proxy.phaseName(site), site & 0xffff, bytes, (wire.monotonicNs() -| t0) / std.time.ns_per_ms, outcome,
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
