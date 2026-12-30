//! --vision-image-memo: a picture's span tokens, pixels and payload digest by the BLAKE3-256 of its source bytes.
const std = @import("std");
const log = @import("log.zig");

pub const Digest = [32]u8;

/// One remembered preparation.
pub const Entry = struct { tokens: u32, pixels: u64, digest: Digest };

/// One request's lookups, for its log line: pictures = hits + misses; `entries` = the memo's count after the request.
pub const Tally = struct {
    hits: u32 = 0,
    misses: u32 = 0,
    entries: usize = 0,

    pub fn pictures(t: Tally) u32 {
        return t.hits + t.misses;
    }

    /// The request's line, with `args`.
    pub const line = "image memo: pictures={d} hits={d} misses={d} entries={d}";

    pub fn args(t: Tally) struct { u32, u32, u32, usize } {
        return .{ t.pictures(), t.hits, t.misses, t.entries };
    }

    /// The request's one line (info level).
    pub fn log(t: Tally) void {
        std.log.info(line, t.args());
    }
};

/// Only good preparations are remembered; at `cap` entries, the least recently used entry is evicted in O(1).
pub const Memo = struct {
    const none: u32 = std.math.maxInt(u32);
    const Node = struct {
        key: Digest,
        entry: Entry,
        prev: u32 = none,
        next: u32 = none,
    };

    gpa: std.mem.Allocator,
    cap: u32,
    mutex: std.Io.Mutex = .init,
    map: std.AutoHashMapUnmanaged(Digest, u32) = .empty,
    nodes: std.ArrayList(Node) = .empty,
    head: u32 = none, // most recently used
    tail: u32 = none, // least recently used
    /// Times an entry was evicted because the memo reached `cap`.
    clears: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, cap: u32) Memo {
        return .{ .gpa = gpa, .cap = cap };
    }

    pub fn deinit(m: *Memo) void {
        m.map.deinit(m.gpa);
        m.nodes.deinit(m.gpa);
    }

    /// The memo's key for a picture: the BLAKE3-256 of its source bytes (the image file as the request sent it).
    pub fn key(source: []const u8) Digest {
        var out: Digest = undefined;
        std.crypto.hash.Blake3.hash(source, &out, .{});
        return out;
    }

    fn moveToFront(m: *Memo, idx: u32) void {
        if (m.head == idx) return;
        const n = &m.nodes.items[idx];
        if (n.prev != none) m.nodes.items[n.prev].next = n.next;
        if (n.next != none) m.nodes.items[n.next].prev = n.prev;
        if (m.tail == idx) m.tail = n.prev;
        n.prev = none;
        n.next = m.head;
        if (m.head != none) m.nodes.items[m.head].prev = idx else m.tail = idx;
        m.head = idx;
    }

    pub fn get(m: *Memo, io: std.Io, k: Digest) ?Entry {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        const idx = m.map.get(k) orelse return null;
        m.moveToFront(idx);
        return m.nodes.items[idx].entry;
    }

    /// Remembers `e` under `k`; full (and `k` new): evicts the least recently used entry. Out of memory: not remembered.
    pub fn put(m: *Memo, io: std.Io, k: Digest, e: Entry) void {
        if (m.cap == 0) return;
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        if (m.map.get(k)) |idx| {
            m.nodes.items[idx].entry = e;
            m.moveToFront(idx);
            return;
        }
        if (m.nodes.items.len < m.cap) {
            const idx: u32 = @intCast(m.nodes.items.len);
            m.nodes.append(m.gpa, .{ .key = k, .entry = e, .prev = none, .next = m.head }) catch return;
            m.map.put(m.gpa, k, idx) catch {
                _ = m.nodes.pop();
                return;
            };
            if (m.head != none) m.nodes.items[m.head].prev = idx else m.tail = idx;
            m.head = idx;
            return;
        }
        // Full: evict LRU tail and reuse its node slot in-place (zero reallocation).
        const victim = m.tail;
        const old_key = m.nodes.items[victim].key;
        _ = m.map.remove(old_key);
        m.nodes.items[victim].key = k;
        m.nodes.items[victim].entry = e;
        m.map.putAssumeCapacity(k, victim);
        m.moveToFront(victim);
        m.clears += 1;
        if (std.math.isPowerOfTwo(m.clears)) {
            log.line("image memo: {d} pictures remembered, evicting LRU entries (eviction {d})", .{ m.cap, m.clears });
        }
    }

    pub fn count(m: *Memo, io: std.Io) usize {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        return m.map.count();
    }
};

test "a memo remembers by source, keeps the newest value, and evicts the least recently used entry when full" {
    const io = std.testing.io;
    var m: Memo = .init(std.testing.allocator, 2);
    defer m.deinit();
    const a = Memo.key("a");
    const b = Memo.key("b");
    const c = Memo.key("c");
    try std.testing.expect(m.get(io, a) == null);
    m.put(io, a, .{ .tokens = 1, .pixels = 10, .digest = Memo.key("pa") });
    m.put(io, b, .{ .tokens = 2, .pixels = 20, .digest = Memo.key("pb") });
    try std.testing.expectEqual(@as(u32, 1), m.get(io, a).?.tokens);
    // full, but `a` is already there: no eviction, `a` becomes MRU (`b` is LRU)
    m.put(io, a, .{ .tokens = 3, .pixels = 30, .digest = Memo.key("pa") });
    try std.testing.expectEqual(@as(u64, 0), m.clears);
    try std.testing.expectEqual(@as(u32, 3), m.get(io, a).?.tokens);
    // full and `c` new: LRU `b` evicted, hot `a` stays cached alongside `c`
    m.put(io, c, .{ .tokens = 4, .pixels = 40, .digest = Memo.key("pc") });
    try std.testing.expectEqual(@as(u64, 1), m.clears);
    try std.testing.expectEqual(@as(usize, 2), m.count(io));
    try std.testing.expect(m.get(io, b) == null);
    try std.testing.expectEqual(@as(u32, 3), m.get(io, a).?.tokens);
    try std.testing.expectEqualSlices(u8, &Memo.key("pc"), &m.get(io, c).?.digest);
}

test "a memo of 0 pictures remembers nothing" {
    const io = std.testing.io;
    var m: Memo = .init(std.testing.allocator, 0);
    defer m.deinit();
    m.put(io, Memo.key("a"), .{ .tokens = 1, .pixels = 1, .digest = Memo.key("p") });
    try std.testing.expectEqual(@as(usize, 0), m.count(io));
}

test "a request's tally reads as its log line" {
    const t: Tally = .{ .hits = 1, .misses = 2, .entries = 5 };
    const text = try std.fmt.allocPrint(std.testing.allocator, Tally.line, t.args());
    defer std.testing.allocator.free(text);
    try std.testing.expectEqualStrings("image memo: pictures=3 hits=1 misses=2 entries=5", text);
}
