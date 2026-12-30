//! Bounded request bodies, fixed-length or chunked, refused as the Python server refuses them.
const std = @import("std");
const json = @import("json.zig");
const errors = @import("errors.zig");
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const limit = 32 * 1024 * 1024;
pub const max_configurable_mib: usize = 1024;
const metadata_limit = 65536;

/// Effective request body limit: TF_HTTP_BODY_LIMIT_MIB (1..1024 MiB), else the default 32 MiB.
pub fn configuredLimit() usize {
    return parseLimitMib(if (std.c.getenv("TF_HTTP_BODY_LIMIT_MIB")) |p| std.mem.span(p) else null);
}

fn parseLimitMib(raw: ?[]const u8) usize {
    const s = raw orelse return limit;
    const text = std.mem.trim(u8, s, " \t\r\n");
    if (text.len == 0) return limit;
    const mib = std.fmt.parseInt(usize, text, 10) catch return limit;
    if (mib < 1 or mib > max_configurable_mib) return limit;
    return mib * 1024 * 1024;
}

/// A body, or the refusal a RequestError carries (the connection then closes).
pub const Body = union(enum) { ok: []const u8, refused: []const u8 };

fn refuse(c: *Conn, message: []const u8) Body {
    c.close = true; // once framing is uncertain, unread bytes must not become another request
    return .{ .refused = message };
}

fn isSpace(ch: u8) bool {
    return switch (ch) {
        ' ', '\t', '\n', '\r', 0x0b, 0x0c, 0x1c...0x1f, 0x85, 0xa0 => true,
        else => false,
    };
}

fn strip(s: []const u8) []const u8 {
    var start: usize = 0;
    var end = s.len;
    while (start < end and isSpace(s[start])) start += 1;
    while (end > start and isSpace(s[end - 1])) end -= 1;
    return s[start..end];
}

/// Reads one body without consuming the next request on the connection.
pub fn read(c: *Conn, a: Allocator, max: usize) Allocator.Error!Body {
    const too_big = try std.fmt.allocPrint(a, "request body exceeds the {d} MiB limit", .{max / (1024 * 1024)});
    var transfers = false;
    var lengths = false;
    for (c.headers) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "Transfer-Encoding")) transfers = true;
        if (std.ascii.eqlIgnoreCase(h.name, "Content-Length")) lengths = true;
    }
    if (transfers) {
        if (lengths) return refuse(c, "Content-Length and Transfer-Encoding cannot be combined");
        var codings: usize = 0;
        var chunked = true;
        for (c.headers) |h| {
            if (!std.ascii.eqlIgnoreCase(h.name, "Transfer-Encoding")) continue;
            var it = std.mem.splitScalar(u8, h.value, ',');
            while (it.next()) |coding| {
                codings += 1;
                if (!std.ascii.eqlIgnoreCase(strip(coding), "chunked")) chunked = false;
            }
        }
        if (!chunked or codings != 1 or !std.mem.eql(u8, c.version, "HTTP/1.1"))
            return refuse(c, "unsupported request Transfer-Encoding; expected chunked over HTTP/1.1");
        return chunks(c, a, max, too_big);
    }
    if (!lengths) return .{ .ok = "" };
    var size: ?u64 = null;
    for (c.headers) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "Content-Length")) continue;
        var it = std.mem.splitScalar(u8, h.value, ',');
        while (it.next()) |raw| {
            const value = strip(raw);
            if (value.len == 0 or value.len > 4300) return refuse(c, "invalid Content-Length");
            for (value) |ch| if (!std.ascii.isDigit(ch)) return refuse(c, "invalid Content-Length");
            const n = std.fmt.parseInt(u64, value, 10) catch std.math.maxInt(u64);
            if (size != null and size.? != n) return refuse(c, "conflicting Content-Length values");
            size = n;
        }
    }
    if (size.? > max) return refuse(c, too_big);
    var body: std.ArrayList(u8) = .empty;
    try body.ensureTotalCapacityPrecise(a, @intCast(size.?));
    if ((c.readExact(a, &body, @intCast(size.?)) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => 0,
    }) != size.?) return refuse(c, "incomplete request body");
    return .{ .ok = body.items };
}

fn metaLine(c: *Conn, scratch: *std.ArrayList(u8)) Allocator.Error!?[]const u8 {
    scratch.clearRetainingCapacity();
    var wait = c.timeouts.read_ms;
    while (true) {
        const avail = c.buf[c.start..c.end];
        const left = (metadata_limit + 1) - scratch.items.len;
        const scan = avail[0..@min(avail.len, left)];
        if (std.mem.indexOfScalar(u8, scan, '\n')) |i| {
            try scratch.appendSlice(c.gpa, scan[0 .. i + 1]);
            c.start += i + 1;
            break;
        }
        try scratch.appendSlice(c.gpa, scan);
        c.start += scan.len;
        if (scratch.items.len >= metadata_limit + 1) break;
        const got = c.fill(wait) catch return null;
        if (got == 0) break;
        wait = c.timeouts.read_ms;
    }
    const data = scratch.items;
    if (data.len > metadata_limit or !std.mem.endsWith(u8, data, "\r\n")) return null;
    return data[0 .. data.len - 2];
}

fn chunks(c: *Conn, a: Allocator, max: usize, too_big: []const u8) Allocator.Error!Body {
    // Accumulate chunked bodies on the freeing allocator `c.gpa` so geometric ArrayList growth does not strand
    // 2-5x abandoned buffers in the request ArenaAllocator, then copy once at exact size into `a`.
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(c.gpa);
    var meta: std.ArrayList(u8) = .empty;
    defer meta.deinit(c.gpa);
    var crlf: std.ArrayList(u8) = .empty;
    defer crlf.deinit(c.gpa);
    var extensions: usize = 0;
    while (true) {
        const head = try metaLine(c, &meta) orelse return refuse(c, "invalid or oversized chunked request framing");
        const semi = std.mem.indexOfScalar(u8, head, ';');
        const size_text = if (semi) |i| std.mem.trimEnd(u8, head[0..i], " \t") else head;
        if (size_text.len == 0) return refuse(c, "invalid chunk size");
        for (size_text) |ch| if (!std.ascii.isHex(ch)) return refuse(c, "invalid chunk size");
        if (semi) |i| extensions += head.len - i - 1;
        if (extensions > metadata_limit) return refuse(c, "chunk extensions exceed the request framing limit");
        const size = std.fmt.parseInt(u64, size_text, 16) catch std.math.maxInt(u64);
        if (size > max or body.items.len + size > max) return refuse(c, too_big);
        if (size == 0) {
            var trailers: usize = 0;
            while (true) {
                const trailer = try metaLine(c, &meta) orelse return refuse(c, "invalid or oversized chunked request framing");
                if (trailer.len == 0) return .{ .ok = if (body.items.len == 0) "" else try a.dupe(u8, body.items) };
                trailers += trailer.len + 2;
                if (trailers > metadata_limit or !trailerName(trailer)) return refuse(c, "invalid or oversized request trailers");
            }
        }
        const got = c.readExact(c.gpa, &body, @intCast(size)) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => 0,
        };
        if (got != size) return refuse(c, "incomplete request body");
        crlf.clearRetainingCapacity();
        const n = c.readExact(c.gpa, &crlf, 2) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => 0,
        };
        if (n != 2) return refuse(c, "incomplete request body");
        if (!std.mem.eql(u8, crlf.items, "\r\n")) return refuse(c, "invalid chunk terminator");
    }
}

/// A trailer opens with a token and a colon.
fn trailerName(line: []const u8) bool {
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        const ch = line[i];
        const token = std.ascii.isAlphanumeric(ch) or std.mem.indexOfScalar(u8, "!#$%&'*+.^_`|~-", ch) != null;
        if (!token) break;
    }
    return i > 0 and i < line.len and line[i] == ':';
}

/// The body as JSON (an empty body reads as ``{}``): a framing refusal, or the decoder's message as another exception.
pub fn readJson(conn: *Conn, cx: *errors.Cx) errors.Refused!json.Value {
    const raw = switch (try read(conn, cx.a, configuredLimit())) {
        .ok => |b| b,
        .refused => |message| return cx.refuse(message),
    };
    return switch (try json.parse(cx.a, if (raw.len == 0) "{}" else raw)) {
        .ok => |v| v,
        .err => |message| cx.other(message),
    };
}

test "parseLimitMib defaults to 32 MiB and honors valid MiB overrides" {
    try std.testing.expectEqual(@as(usize, 32 * 1024 * 1024), parseLimitMib(null));
    try std.testing.expectEqual(@as(usize, 32 * 1024 * 1024), parseLimitMib(""));
    try std.testing.expectEqual(@as(usize, 32 * 1024 * 1024), parseLimitMib("0"));
    try std.testing.expectEqual(@as(usize, 32 * 1024 * 1024), parseLimitMib("bad"));
    try std.testing.expectEqual(@as(usize, 32 * 1024 * 1024), parseLimitMib("2048"));
    try std.testing.expectEqual(@as(usize, 32 * 1024 * 1024), parseLimitMib("32"));
    try std.testing.expectEqual(@as(usize, 128 * 1024 * 1024), parseLimitMib("128"));
    try std.testing.expectEqual(@as(usize, 256 * 1024 * 1024), parseLimitMib(" 256 "));
}
