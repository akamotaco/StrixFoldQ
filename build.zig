const std = @import("std");
const builtin = @import("builtin");
const hip_dsv41_build = @import("zig/build/hip_dsv41.zig");

comptime {
    const required = std.mem.trim(u8, @embedFile(".zig-version"), "\r\n");
    if (!std.mem.eql(u8, builtin.zig_version_string, required))
        @compileError("StrixFold's Zig engine requires Zig " ++ required);
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const release_version = b.option([]const u8, "version", "Version string override (default: build.zig.zon)");
    const build_options = b.addOptions();
    const manifest = @import("build.zig.zon");
    build_options.addOption([]const u8, "version", release_version orelse manifest.version);
    const optimize = b.option(std.builtin.OptimizeMode, "optimize", "debug, safe, fast or small (default fast)") orelse .fast;
    const test_step = b.step("test", "Host-side unit tests (no GPU work)");
    if (target.result.os.tag == .linux) {
        hip_dsv41_build.targets(b, target, optimize, build_options, test_step);
    }
}
