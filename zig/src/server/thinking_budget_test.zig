//! Thinking budget modes (`hard` and `soft`), `thinking_token_budget` alias, and server defaults.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const json = server.json;
const errors = server.errors;
const model_text = @import("model_text.zig");
const openai = @import("openai.zig");
const anthropic_translate = @import("anthropic_translate.zig");
const Conn = @import("http_conn.zig").Conn;

const think_end_id: u32 = 250;

/// Byte-level test tokenizer that knows `</think>` so `Server.init` builds `think_close` and `think_soft_cue`.
const ThinkText = struct {
    fn text(t: *@This()) model_text.Text {
        return .{ .ctx = t, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource } };
    }

    fn encode(_: *anyopaque, a: std.mem.Allocator, input: []const u8, _: bool) model_text.Error![]u32 {
        const ids = try a.alloc(u32, input.len);
        for (input, ids) |byte, *id| id.* = byte;
        return ids;
    }

    fn decode(_: *anyopaque, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (ids) |id| {
            if (id == think_end_id) try out.appendSlice(a, "</think>") else try out.append(a, @intCast(id));
        }
        return out.toOwnedSlice(a);
    }

    fn tokenId(_: *anyopaque, piece: []const u8) ?u32 {
        return if (std.mem.eql(u8, piece, "</think>")) think_end_id else null;
    }

    fn tokenString(_: *anyopaque, a: std.mem.Allocator, id: u32) std.mem.Allocator.Error![]u8 {
        return if (id == think_end_id) a.dupe(u8, "</think>") else std.fmt.allocPrint(a, "{d}", .{id});
    }

    fn vocabSize(_: *anyopaque) u32 {
        return 256;
    }

    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }

    fn render(_: *anyopaque, a: std.mem.Allocator, _: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error![]u8 {
        return a.dupe(u8, "prompt");
    }

    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
};

/// Captures the last submitted `api.Request`'s thinking budget fields.
const CaptureEngine = struct {
    think_budget: u32 = 0,
    think_soft_at: u32 = 0,
    think_soft_deadline: u32 = 0,
    think_soft_cue_len: usize = 0,
    think_soft_breaks_len: usize = 0,
    think_close_len: usize = 0,
    think_end: ?u32 = null,
    submitted: usize = 0,

    fn engine(e: *@This()) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }

    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 131072 };
    }

    fn submit(ctx: *anyopaque, id: api.Id, r: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *CaptureEngine = @ptrCast(@alignCast(ctx));
        e.submitted += 1;
        e.think_budget = r.think_budget;
        e.think_soft_at = r.think_soft_at;
        e.think_soft_deadline = r.think_soft_deadline;
        e.think_soft_cue_len = r.think_soft_cue.len;
        e.think_soft_breaks_len = r.think_soft_breaks.len;
        e.think_close_len = r.think_close.len;
        e.think_end = r.think_end;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{ think_end_id, 'o', 'k' } });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop, .stats = .{ .think_soft_cut = r.think_soft_at > 0 } } });
    }

    fn cancel(_: *anyopaque, _: api.Id) void {}

    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }

    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Seen = struct {
    status: ?u16 = null,
    message: [512]u8 = undefined,
    len: usize = 0,
    cut: [32]u8 = undefined,
    cut_len: usize = 0,

    fn out(c: *Seen) openai.Out {
        return .{ .ctx = c, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }

    fn open(_: *anyopaque, _: usize) error{Closed}!void {}
    fn event(_: *anyopaque, _: ?json.Value) error{Closed}!void {}

    fn reply(ctx: *anyopaque, status: u16, payload: json.Value) void {
        const c: *Seen = @ptrCast(@alignCast(ctx));
        c.status = status;
        if (payload.get("error")) |err| if (err.get("message")) |m| if (m == .string) {
            c.len = @min(m.string.len, c.message.len);
            @memcpy(c.message[0..c.len], m.string[0..c.len]);
        };
        if (payload.get("tensorfold")) |tf| if (tf.get("thinking_budget_cut")) |cut| if (cut == .string) {
            c.cut_len = @min(cut.string.len, c.cut.len);
            @memcpy(c.cut[0..c.cut_len], cut.string[0..c.cut_len]);
        };
    }
};

fn sendChat(srv: *server.Server, body_text: []const u8) !Seen {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var seen: Seen = .{};
    openai.run(srv, a, seen.out(), .{ .conn = &conn }, true, (try json.parse(a, body_text)).ok);
    return seen;
}

test "thinking_budget hard and soft modes, vLLM thinking_token_budget alias, and 400 validation" {
    const gpa = std.testing.allocator;
    var text: ThinkText = .{};
    var eng: CaptureEngine = .{};
    const srv = try server.Server.init(gpa, std.testing.io, eng.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = true,
        .thinking_budget = 512,
        .thinking_budget_mode = .soft,
    }, null);
    defer srv.deinit();

    // 1. Server defaults: budget=512, mode=soft -> soft window [at, deadline], soft cue and newline bitset populated.
    const r1 = try sendChat(srv, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    try std.testing.expectEqual(@as(?u16, 200), r1.status);
    try std.testing.expectEqual(@as(u32, 512), eng.think_budget);
    const w512 = api.thinkSoftWindow(512, srv.think_soft_cue.len);
    try std.testing.expectEqual(w512.at, eng.think_soft_at);
    try std.testing.expectEqual(w512.deadline, eng.think_soft_deadline);
    try std.testing.expect(eng.think_soft_at > 0 and eng.think_soft_deadline >= eng.think_soft_at and eng.think_soft_deadline < 512);
    try std.testing.expectEqual(srv.think_soft_cue.len, eng.think_soft_cue_len);
    try std.testing.expect(eng.think_soft_breaks_len > 0);
    try std.testing.expect((srv.think_soft_breaks['\n' >> 6] & (@as(u64, 1) << @intCast('\n' & 63))) != 0);
    try std.testing.expectEqualStrings("soft", r1.cut[0..r1.cut_len]);

    // 2. Per-request mode override to hard disables soft_at while keeping budget.
    const r2 = try sendChat(srv, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking_budget\":256,\"thinking_budget_mode\":\"hard\"}");
    try std.testing.expectEqual(@as(?u16, 200), r2.status);
    try std.testing.expectEqual(@as(u32, 256), eng.think_budget);
    try std.testing.expectEqual(@as(u32, 0), eng.think_soft_at);
    try std.testing.expectEqual(@as(usize, 0), r2.cut_len);

    // 3. vLLM alias thinking_token_budget works when thinking_budget is absent.
    const r3 = try sendChat(srv, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking_token_budget\":1024}");
    try std.testing.expectEqual(@as(?u16, 200), r3.status);
    try std.testing.expectEqual(@as(u32, 1024), eng.think_budget);
    try std.testing.expectEqual(api.thinkSoftAt(1024, srv.think_soft_cue.len), eng.think_soft_at);

    // 4. Invalid thinking_budget_mode is refused with HTTP 400 before hitting the engine.
    const before = eng.submitted;
    const r4 = try sendChat(srv, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking_budget_mode\":\"gentle\"}");
    try std.testing.expectEqual(@as(?u16, 400), r4.status);
    try std.testing.expectEqual(before, eng.submitted);
    try std.testing.expect(std.mem.indexOf(u8, r4.message[0..r4.len], "thinking_budget_mode") != null);

    // 5. Anthropic /v1/messages translates thinking.budget_tokens -> thinking_budget and inherits server soft mode.
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };
    const abody = (try json.parse(a, "{\"model\":\"m\",\"max_tokens\":1024,\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":512},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}")).ok;
    const chat_body = try anthropic_translate.translate(&cx, abody, false);
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var seen_a: Seen = .{};
    openai.run(srv, a, seen_a.out(), .{ .conn = &conn }, true, chat_body);
    try std.testing.expectEqual(@as(?u16, 200), seen_a.status);
    try std.testing.expectEqual(@as(u32, 512), eng.think_budget);
    try std.testing.expectEqual(api.thinkSoftAt(512, srv.think_soft_cue.len), eng.think_soft_at);

    // 6. llama.cpp / pi alias thinking_budget_tokens works when other budget fields are absent.
    const r6 = try sendChat(srv, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking_budget_tokens\":768}");
    try std.testing.expectEqual(@as(?u16, 200), r6.status);
    try std.testing.expectEqual(@as(u32, 768), eng.think_budget);

    // 7. Auto safety guard (default ON): clamps oversized budget to max_tokens - reserve, and auto-caps unset budget on 32K/64K.
    const r7 = try sendChat(srv, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":512,\"thinking_budget\":4096}");
    try std.testing.expectEqual(@as(?u16, 200), r7.status);
    try std.testing.expectEqual(@as(u32, 384), eng.think_budget); // 512 - 128

    // Per-request opt-out: thinking_budget_auto=false leaves oversized budget unclamped.
    const r8 = try sendChat(srv, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":512,\"thinking_budget\":4096,\"thinking_budget_auto\":false}");
    try std.testing.expectEqual(@as(?u16, 200), r8.status);
    try std.testing.expectEqual(@as(u32, 4096), eng.think_budget);

    // Invalid thinking_budget_auto is refused with HTTP 400.
    const r9 = try sendChat(srv, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking_budget_auto\":\"yes\"}");
    try std.testing.expectEqual(@as(?u16, 400), r9.status);
    try std.testing.expect(std.mem.indexOf(u8, r9.message[0..r9.len], "thinking_budget_auto") != null);

    // Unset server budget (0) with auto=true auto-caps 32K -> 30720 and 64K -> 63488; auto=false keeps 0.
    const srv_unset = try server.Server.init(gpa, std.testing.io, eng.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = true,
        .thinking_budget = 0,
        .thinking_budget_mode = .soft,
        .thinking_budget_auto = true,
    }, null);
    defer srv_unset.deinit();
    const r32 = try sendChat(srv_unset, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":32768}");
    try std.testing.expectEqual(@as(?u16, 200), r32.status);
    try std.testing.expectEqual(@as(u32, 30720), eng.think_budget);
    const r64 = try sendChat(srv_unset, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":65536}");
    try std.testing.expectEqual(@as(?u16, 200), r64.status);
    try std.testing.expectEqual(@as(u32, 63488), eng.think_budget);
    const r64_off = try sendChat(srv_unset, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":65536,\"thinking_budget_auto\":false}");
    try std.testing.expectEqual(@as(?u16, 200), r64_off.status);
    try std.testing.expectEqual(@as(u32, 0), eng.think_budget);
}
