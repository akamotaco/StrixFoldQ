//! Shared helpers for the native GPU lane hosts (`native/hip.zig` and `native/cuda.zig`).
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const Allocator = std.mem.Allocator;

pub const gib: f64 = 1 << 30;

/// A lone driver returns false at completion or true when yield hands it to the lane core.
pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool) anyerror!bool;

pub fn getenv(name: [:0]const u8) ?[]const u8 {
    return std.mem.span(std.c.getenv(name) orelse return null);
}

/// A variable's whole number: null when unset or empty, an error for anything else that is not one.
pub fn envNumber(text: ?[]const u8) error{Invalid}!?u32 {
    const t = std.mem.trim(u8, text orelse return null, " ");
    if (t.len == 0) return null;
    return std.fmt.parseInt(u32, t, 10) catch error.Invalid;
}

/// The flag's value, else the variable's, else `default`; `problem` names a variable that is not a whole number.
pub fn setting(a: Allocator, flag: ?u32, name: [:0]const u8, default: u32, problem: *[]const u8) !?u32 {
    if (flag) |v| return v;
    const v = envNumber(getenv(name)) catch {
        problem.* = try std.fmt.allocPrint(a, "{s}={s}: a whole number", .{ name, getenv(name).? });
        return null;
    };
    return v orelse default;
}

/// The model's window (config.json's max_position_embeddings, text_config's first), 0 when it names none.
pub fn modelContext(a: Allocator, io: std.Io, dir: []const u8) i64 {
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return 0;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch return 0;
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return 0;
    if (doc != .object) return 0;
    const text = if (doc.object.get("text_config")) |t| (if (t == .object) t else doc) else doc;
    const limit = text.object.get("max_position_embeddings") orelse doc.object.get("max_position_embeddings") orelse return 0;
    return if (limit == .integer and limit.integer > 0) limit.integer else 0;
}

/// Prompt plus reply tokens a request may use: --context (0: the model's window), else the family default within it.
pub fn contextWindow(requested: ?i64, native: i64, default: i64) error{ Negative, NoNative, PastNative }!i64 {
    const r = requested orelse return if (native > 0) @min(default, native) else default;
    if (r < 0) return error.Negative;
    if (r == 0) return if (native > 0) native else error.NoNative;
    if (native > 0 and r > native) return error.PastNative;
    return r;
}

/// A /proc file's text, streamed: procfs reports size 0, and a positional read (readFileAlloc) stops there.
pub fn procText(a: Allocator, io: std.Io, path: []const u8) ?[]u8 {
    var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var r = file.readerStreaming(io, &buf);
    return r.interface.allocRemaining(a, .limited(1 << 20)) catch null;
}

/// A family's reasoning efforts as numbers its chat template takes (F.efforts: name and value), else none.
pub fn familyEfforts(comptime F: type) []const api.Effort {
    if (!@hasDecl(F, "efforts")) return &.{};
    const table = comptime blk: {
        var out: [F.efforts.len]api.Effort = undefined;
        for (F.efforts, &out) |e, *o| o.* = .{ .name = e.name, .value = e.value };
        break :blk out;
    };
    return &table;
}

pub fn toGib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / gib;
}

/// Wraps a family's lane backend so every call makes `HostT`'s GPU context current on the calling thread.
pub fn makeBackendVTable(comptime HostT: type, inner: lanes.backend.Backend) lanes.backend.Backend.VTable {
    const v = inner.vtable;
    return .{
        .prefill = struct {
            fn f(p: *anyopaque, s: *lanes.Stream) anyerror!void {
                const x = HostT.bind(p);
                return x.inner.vtable.prefill(x.inner.ptr, s);
            }
        }.f,
        .prefill_slice = if (v.prefill_slice != null) struct {
            fn f(p: *anyopaque, s: *lanes.Stream, budget_ns: u64) anyerror!bool {
                const x = HostT.bind(p);
                return x.inner.vtable.prefill_slice.?(x.inner.ptr, s, budget_ns);
            }
        }.f else null,
        .first = struct {
            fn f(p: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
                const x = HostT.bind(p);
                return x.inner.vtable.first(x.inner.ptr, s, position);
            }
        }.f,
        .queue = struct {
            fn f(p: *anyopaque, s: *lanes.Stream, feed: lanes.backend.Feed, position: u64) anyerror!u64 {
                const x = HostT.bind(p);
                return x.inner.vtable.queue(x.inner.ptr, s, feed, position);
            }
        }.f,
        .read = struct {
            fn f(p: *anyopaque, handle: u64) anyerror!u32 {
                const x = HostT.bind(p);
                return x.inner.vtable.read(x.inner.ptr, handle);
            }
        }.f,
        .verify = struct {
            fn f(p: *anyopaque, w: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
                const x = HostT.bind(p);
                return x.inner.vtable.verify(x.inner.ptr, w, out);
            }
        }.f,
        .keep = struct {
            fn f(p: *anyopaque, w: []const lanes.backend.Window, paths: []const []const u32) anyerror!void {
                const x = HostT.bind(p);
                return x.inner.vtable.keep(x.inner.ptr, w, paths);
            }
        }.f,
        .draft = struct {
            fn f(p: *anyopaque, r: []const lanes.backend.DraftRequest) anyerror!void {
                const x = HostT.bind(p);
                return x.inner.vtable.draft(x.inner.ptr, r);
            }
        }.f,
        .unspeculate = if (v.unspeculate != null) struct {
            fn f(p: *anyopaque, s: *lanes.Stream) anyerror!void {
                const x = HostT.bind(p);
                return x.inner.vtable.unspeculate.?(x.inner.ptr, s);
            }
        }.f else null,
        .probabilities = if (v.probabilities != null) struct {
            fn f(p: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
                const x = HostT.bind(p);
                return x.inner.vtable.probabilities.?(x.inner.ptr, s, out);
            }
        }.f else null,
        .tree = if (v.tree != null) struct {
            fn f(p: *anyopaque, s: *lanes.Stream, gpa: Allocator) anyerror!?lanes.stream.Held {
                const x = HostT.bind(p);
                return x.inner.vtable.tree.?(x.inner.ptr, s, gpa);
            }
        }.f else null,
        .alternatives = if (v.alternatives != null) struct {
            fn f(p: *anyopaque, s: *lanes.Stream, out: []lanes.backend.Alternative) anyerror!usize {
                const x = HostT.bind(p);
                return x.inner.vtable.alternatives.?(x.inner.ptr, s, out);
            }
        }.f else null,
        .release = struct {
            fn f(p: *anyopaque, s: *lanes.Stream) void {
                const x = HostT.bind(p);
                x.inner.vtable.release(x.inner.ptr, s);
            }
        }.f,
    };
}
