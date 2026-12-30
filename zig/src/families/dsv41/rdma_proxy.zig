//! TF_COLL_KIND=rdma: tcp_proxy's slot collective, each exchange one RC write with immediate (COLLECTIVES-DESIGN 3.6).
const std = @import("std");
const gpu = @import("gpu");
const coll = @import("coll.zig");
const Fan = @import("fan.zig").Fan;
const tcp_coll = @import("tcp_coll.zig");
const tcp_proxy = @import("tcp_proxy.zig");
pub const nic = @import("rdma_nic.zig");
pub const Core = @import("rdma_core.zig").Core;

const c = std.c;
const Verbs = nic.Verbs;
const Nic = nic.Nic;
pub const Shared = tcp_proxy.Shared;
pub const max_slots = tcp_proxy.max_slots;
pub const Error = nic.Error;
const ProxySlab = tcp_proxy.ProxySlab;

/// The same slab, kernels, generation protocol and fault contract as tcp_proxy; graph capture is unchanged.
pub const RdmaProxy = struct {
    gpa: std.mem.Allocator,
    d: *const gpu.Driver,
    rank: u32,
    host: *tcp_coll.TcpColl,
    verbs: Verbs,
    nic: Nic,
    peer: nic.Info,
    epoch: [16]u8,
    ps: ProxySlab,
    progress_ns: u64,
    proxy_cpu: i32,
    thread: ?std.Thread = null,
    stop: std.atomic.Value(u32) = .init(0),
    /// the proxy's failure (coll.Error as a code), 0 while healthy
    failed: std.atomic.Value(u32) = .init(0),
    /// gathers the proxy has completed (diagnostics)
    exchanged: std.atomic.Value(u64) = .init(0),

    const vtable: coll.Coll.VTable = .{ .all_gather = allGather, .abort = abort, .close = close, .gather_begin = gatherBegin, .gather_end = gatherEnd, .check = check, .counts = counts };

    fn counts(ptr: *anyopaque) coll.Coll.Counts {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        return .{ .staged = @atomicLoad(u64, &t.ps.shared.seq, .acquire), .cable1 = t.exchanged.load(.acquire), .host = t.host.w.seq };
    }

    fn check(ptr: *anyopaque) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.ps.status(&t.failed)) |e| return e;
    }

    fn coll_(t: *RdmaProxy) coll.Coll {
        return .{
            .ptr = t,
            .vtable = &vtable,
            .rank = t.rank,
            .world = 2,
            .capturable = true,
            .slot_cap = @intCast(nic.capacity(t.ps.slot_bytes)),
            .direct_bufs = .{ t.ps.directDev(0), t.ps.directDev(1), t.ps.directDev(2), t.ps.directDev(3) },
            .direct_buf_bytes = @intCast(t.ps.direct_bytes),
            .direct_engram_base = t.ps.directExtraDev(),
            .direct_engram_bytes = @intCast(t.ps.direct_extra_bytes),
        };
    }

    fn poisonOpaque(ptr: *anyopaque, code: u32) void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        t.poison(code);
    }

    fn poison(t: *RdmaProxy, code: u32) void {
        _ = t.failed.cmpxchgStrong(0, code, .acq_rel, .acquire);
        tcp_proxy.raiseAbort(t.ps.shared);
        t.nic.toErr();
        t.host.w.abort();
    }

    fn proxyLoop(t: *RdmaProxy) void {
        tcp_proxy.TcpProxy.pin(t.proxy_cpu);
        var core: Core = .{
            .shared = t.ps.shared,
            .tx = t.ps.txSlice(),
            .rx = t.ps.rxSlice(),
            .rx_dev_base = t.ps.dev + t.ps.rx_off,
            .direct_count = t.ps.direct_count,
            .direct_bytes = t.ps.direct_bytes,
            .nslot = t.ps.nslot,
            .slot_bytes = t.ps.slot_bytes,
            .nic = &t.nic,
            .peer_rx = t.peer.rx_base,
            .peer_rkey = t.peer.rkey,
            .epoch = t.epoch,
            .stop = &t.stop,
            .exchanged = &t.exchanged,
            .progress_ns = t.progress_ns,
            .peer_fd = t.host.w.fds[0],
            .rank = t.rank,
            .warn_ns = t.host.gpu_warn_ns,
        };
        const code = core.run();
        if (code != 0) t.poison(code);
    }

    fn allGather(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        return t.ps.allGather(t.rank, t.host, &t.failed, t, poisonOpaque, stream, site, send, recv, bytes);
    }

    fn gatherBegin(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        return t.ps.gatherBegin(t.rank, t.host, &t.failed, t, poisonOpaque, stream, site, send, recv, bytes);
    }

    fn gatherEnd(ptr: *anyopaque, stream: gpu.Stream) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        return t.ps.gatherEnd(t.rank, t.host, &t.failed, t, poisonOpaque, stream);
    }

    fn abort(ptr: *anyopaque, reason: coll.Reason) void {
        _ = reason;
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        t.poison(4);
        t.host.coll_().vtable.abort(t.host, .cancelled);
    }

    fn close(ptr: *anyopaque) void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        t.stop.store(1, .release);
        @atomicStore(u32, &t.ps.shared.abort, 1, .release); // ends any device wait
        t.nic.toErr(); // posted work flushes; the loop leaves
        if (t.thread) |th| th.join();
        // queued kernels see the abort word and leave the slab alone; the MRs go after they drained and the QP is gone
        _ = t.d.api.hipDeviceSynchronize();
        t.nic.close();
        t.verbs.close();
        t.ps.slab.free();
        t.host.coll_().vtable.close(t.host);
        const gpa = t.gpa;
        gpa.destroy(t);
    }
};

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const gpu.Context, kit: *const gpu.Kit, fan: *const Fan, id: *const coll.Identity) anyerror!coll.Coll {
    _ = io;
    const d = ctx.d;
    const slot_kib = try tcp_proxy.envU("TF_COLL_SLOT_KIB", 4352); // 4.25 MiB: a 16-row head gather (4,136,960 B) plus the trailer fits
    const slot_bytes = std.mem.alignForward(u64, slot_kib << 10, 4096);
    if (slot_bytes <= nic.trailer_bytes) {
        std.log.err("collectives: TF_COLL_SLOT_KIB={d}: kind=rdma needs a positive slot larger than the {d}-byte trailer", .{ slot_kib, nic.trailer_bytes });
        return error.BadSetting;
    }
    const direct_kib = try tcp_proxy.envU("TF_COLL_DIRECT_KIB", if (slot_kib >= 20480) 81920 else 0);
    // When direct zero-copy buffers are active, staged gathers are rare and sequential: 2 slots suffice (-51 MiB slab).
    const default_nslot: u64 = if (direct_kib > 0) 2 else 8;
    const nslot: u32 = @intCast(try tcp_proxy.envU("TF_COLL_SLOTS", default_nslot));
    if (nslot < 2 or nslot > max_slots) {
        std.log.err("collectives: TF_COLL_SLOTS={d}: kind=rdma needs 2 to {d} slots (receive-slot reuse is safe only transitively)", .{ nslot, max_slots });
        return error.BadSetting;
    }
    const direct_bytes: u64 = if (direct_kib > 0) std.mem.alignForward(u64, direct_kib << 10, 4096) else 0;
    // 2 direct buffers suffice: each prefill half's ga and gm are strictly sequential (guarded by tx_acked >= q
    // in rdma_core), and decode/draft pack 4 disjoint slices inside direct_bufs[0..2] (-320 MiB/node @ 8K).
    const direct_count: u32 = if (direct_bytes > 0) 2 else 0;
    // Shared single-set engram_direct (p0 + p1: 248 MiB at cap=4096, 124 MiB at cap=2048) fits exactly in direct_bytes * 31 / 20 (-8 MiB/node @ 8K).
    const direct_extra_bytes: u64 = if (direct_bytes > 0) std.mem.alignForward(u64, direct_bytes * 31 / 20, 4096) else 0;
    const proxy_cpu: i32 = try tcp_proxy.envI("TF_COLL_PROXY_CPU", 6);
    const stripe_kib = try tcp_proxy.envU("TF_COLL_PROXY_STRIPE_KIB", 0);
    if (stripe_kib != 0) {
        std.log.err("collectives: TF_COLL_PROXY_STRIPE_KIB={d}: kind=rdma moves every slot gather over one QP (a second thread breaks the one-sequence rule)", .{stripe_kib});
        return error.BadSetting;
    }
    const gid_index = nic.parseGidIndex(if (c.getenv("TF_RDMA_GID_INDEX")) |v| std.mem.span(v) else null) catch {
        std.log.err("collectives: TF_RDMA_GID_INDEX: a decimal GID index in 0..255", .{});
        return error.BadSetting;
    };
    var vb = try Verbs.open(null);
    errdefer vb.close();
    var name_buf: [64]u8 = undefined;
    const dev_name = try nic.deviceName(&vb, &name_buf, id.rank);
    // the device name is this rank's own (the two boxes may differ), so it is logged, not compared
    var extra_buf: [160]u8 = undefined;
    const extra = if (direct_kib > 0)
        try std.fmt.bufPrint(&extra_buf, "kind=rdma gid={d} tc=0 slots={d} slot_kib={d} direct_kib={d} stripe=0", .{ gid_index, nslot, slot_kib, direct_kib })
    else
        try std.fmt.bufPrint(&extra_buf, "kind=rdma gid={d} tc=0 slots={d} slot_kib={d} stripe=0", .{ gid_index, nslot, slot_kib });
    const se = try tcp_coll.handshake(fan, id, extra);
    const host = try tcp_coll.openHost(gpa, d, id.rank, se, 0);
    errdefer host.coll_().vtable.close(host);
    var ps = try ProxySlab.initWithDirect(d, ctx, kit, nslot, slot_bytes, nic.capacity(slot_bytes), se.settings.gpu_wait_ns, direct_count, direct_bytes, direct_extra_bytes);
    errdefer ps.slab.free();
    const t = try gpa.create(RdmaProxy);
    errdefer gpa.destroy(t);
    t.* = .{
        .gpa = gpa,
        .d = d,
        .rank = id.rank,
        .host = host,
        .verbs = vb,
        .nic = undefined,
        .peer = undefined,
        .epoch = se.epoch,
        .ps = ps,
        .progress_ns = @max(se.settings.opt.progress_ns, se.settings.opt.arrival_ns),
        .proxy_cpu = proxy_cpu,
    };
    t.nic = try Nic.open(&t.verbs, dev_name, gid_index, t.ps.txSlice(), t.ps.rxSlice());
    errdefer t.nic.close();
    t.peer = try nic.exchangeInfo(fan, t.nic.info(nslot, slot_bytes));
    try t.nic.connect(t.peer);
    try nic.startBarrier(fan);
    t.thread = try std.Thread.spawn(.{}, RdmaProxy.proxyLoop, .{t});
    std.log.info("collectives: rdma_proxy on {s} gid={d} (mtu {d}, qp {d} -> peer qp {d}, rkey {x}) with {d} slots of {d} KiB + {d} direct bufs of {d} KiB + {d} MiB engram direct (coherent slab {d} MiB, {d}-byte trailer), proxy thread on CPU {d}, progress deadline {d} ms; larger gathers through tcp_host", .{
        dev_name, gid_index, t.nic.active_mtu, t.nic.qp.qp_num, t.peer.qpn, t.peer.rkey, nslot, slot_bytes >> 10, direct_count, direct_bytes >> 10, direct_extra_bytes >> 20, t.ps.slab.bytes.len >> 20, nic.trailer_bytes, proxy_cpu, t.progress_ns / std.time.ns_per_ms,
    });
    return t.coll_();
}

test {
    _ = @import("rdma_proxy_test.zig");
}
