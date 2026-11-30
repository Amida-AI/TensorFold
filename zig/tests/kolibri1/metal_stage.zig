//! tf-kolibri-metal stage DUMP REV LAYER MODEL_REV: layer 0 of a real dump, stage by stage against CUDA's taps.
//! Compares the residual after attention, the router logits and the picks on the same bytes; prints the first
//! differing row with its top-8 by logit + bias and the 6th-to-7th gap. Information only: exit 0 unless setup fails.
const std = @import("std");
const mtl = @import("metal");
const k1 = @import("kolibri1_metal");
const vs = @import("metal_against.zig");

const fwd = k1.forward;
const fixture = k1.fixture;
const n = fixture.dump.tokens_n;

/// Top-`k` experts of one row by logit + bias (lower id on ties), printed with their scores and the k-th to k+1-th gap.
fn printTop(label: []const u8, logits: []const f32, bias: []const f32, k: usize) void {
    var sc: [384]f32 = undefined;
    var idx: [384]u32 = undefined;
    const e = logits.len;
    if (e > sc.len or e < k + 1) {
        std.debug.print("  {s}: {d} experts, no top-{d} with a runner-up\n", .{ label, e, k });
        return;
    }
    for (0..e) |i| {
        sc[i] = logits[i] + bias[i];
        idx[i] = @intCast(i);
    }
    std.mem.sort(u32, idx[0..e], @as([]const f32, sc[0..e]), struct {
        fn f(s: []const f32, x: u32, y: u32) bool {
            return s[x] > s[y] or (s[x] == s[y] and x < y);
        }
    }.f);
    const shown = @min(e, k + 2);
    std.debug.print("  {s} top {d}:", .{ label, shown });
    for (idx[0..shown]) |i| std.debug.print(" {d}:{d:.7}", .{ i, sc[i] });
    std.debug.print("\n", .{});
    std.debug.print("  {s} gap {d}th to {d}th {d:.9}\n", .{ label, k, k + 1, sc[idx[k - 1]] - sc[idx[k]] });
}

pub fn run(init: std.process.Init, dump_path: []const u8, rev: []const u8, model: []const u8, layer: usize) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var dd = try std.Io.Dir.cwd().openDir(io, dump_path, .{});
    defer dd.close(io);
    const man = try dd.readFileAlloc(io, "stage-manifest", a, .limited(1 << 20));
    const layer_text = try std.fmt.allocPrint(a, "{d}", .{layer});
    if (!std.mem.startsWith(u8, man, "kolibri1-stage 1\n") or !std.mem.eql(u8, vs.manLine(man, "rev") orelse "", rev) or
        !std.mem.eql(u8, vs.manLine(man, "model") orelse "", model) or !std.mem.eql(u8, vs.manLine(man, "layer") orelse "", layer_text))
    {
        std.debug.print("FAIL stage-manifest is not rev {s}, model {s}, layer {d}\n", .{ rev, model, layer });
        return 1;
    }
    const real_path = try std.fmt.allocPrint(a, "{s}/real", .{dump_path});
    var real_dir = try std.Io.Dir.cwd().openDir(io, real_path, .{});
    defer real_dir.close(io);
    const ids = try a.alloc(u32, n);
    var prng = std.Random.DefaultPrng.init(fixture.prompt_seed);
    fixture.prompt(prng.random(), ids, 1024);
    const ids_line = try std.fmt.allocPrint(a, "{d} {x:0>16}", .{ n, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids)) });
    const digest = try fixture.digest(gpa, io, real_path, real_dir);
    const digest_hex = &std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, vs.manLine(man, "ids") orelse "", ids_line) or !std.mem.eql(u8, vs.manLine(man, "case") orelse "", try std.fmt.allocPrint(a, "real {s}", .{digest_hex}))) {
        std.debug.print("FAIL stage-manifest is not this prompt or this checkpoint (ids {s}, checkpoint sha256 {s})\n", .{ ids_line, digest_hex });
        return 1;
    }
    const device = try mtl.Device.init();
    defer device.deinit();
    var w = try k1.weights.load(gpa, io, device, real_path);
    defer w.deinit();
    const c = w.config;
    const slots = c.top_k + 1;
    const cuda_res = std.mem.bytesAsSlice(f32, try vs.load(a, io, dd, man, "stage-res.f32", n * c.hidden * 4));
    const cuda_lg = std.mem.bytesAsSlice(f32, try vs.load(a, io, dd, man, "stage-logits.f32", n * c.experts * 4));
    const cuda_routes = std.mem.bytesAsSlice(u32, try vs.load(a, io, dd, man, "stage-routes.u32", c.layers * n * slots * 4));
    const res_buf = try device.buffer(c.layers * 2 * n * c.hidden * 4, mtl.ResourceOptions.shared);
    defer res_buf.deinit();
    const lg_buf = try device.buffer(n * c.experts * 4, mtl.ResourceOptions.shared);
    defer lg_buf.deinit();
    const picks_buf = try device.buffer(c.layers * n * slots * 4, mtl.ResourceOptions.shared);
    defer picks_buf.deinit();
    @memset(picks_buf.slice(u32, c.layers * n * slots), fixture.poison);
    var model_m = try fwd.Model.init(gpa, device, &w, n, n, .{});
    defer model_m.deinit();
    _ = try model_m.forward(ids, true, .{ .buf = res_buf, .picks = .{ .buf = picks_buf, .rows = n, .at = 0 }, .logits = lg_buf });
    const mres = res_buf.slice(f32, n * c.hidden)[0 .. n * c.hidden];
    const mlg = lg_buf.slice(f32, n * c.experts);
    const mpk = picks_buf.slice(u32, c.layers * n * slots)[0 .. c.layers * n * slots];
    const bias = w.layers[0].bias.buf.slice(f32, c.experts);
    const cpk = cuda_routes[0 .. n * slots];
    var first_pick: ?usize = null;
    var pick_rows: usize = 0;
    for (0..n) |r| {
        if (!std.mem.eql(u32, mpk[r * slots ..][0..slots], cpk[r * slots ..][0..slots])) {
            pick_rows += 1;
            if (first_pick == null) first_pick = r;
        }
    }
    report("residual", mres, cuda_res, c.hidden);
    report("router logits", mlg, cuda_lg, c.experts);
    std.debug.print("info picks layer 0: rows differing {d} of {d}\n", .{ pick_rows, n });
    const r = first_pick orelse 0;
    std.debug.print("info first differing pick row {d}: Metal {any}, CUDA {any}\n", .{ r, mpk[r * slots ..][0..slots], cpk[r * slots ..][0..slots] });
    std.debug.print("info row {d} residual hash: Metal {x:0>16}, CUDA {x:0>16}\n", .{ r, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(mres[r * c.hidden ..][0..c.hidden])), std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(cuda_res[r * c.hidden ..][0..c.hidden])) });
    printTop("Metal", mlg[r * c.experts ..][0..c.experts], bias, c.top_k);
    printTop("CUDA ", cuda_lg[r * c.experts ..][0..c.experts], bias, c.top_k);
    return 0;
}

/// Rows whose bits differ, the first such row and the largest absolute difference.
fn report(name: []const u8, mine: []const f32, theirs: []const f32, width: usize) void {
    var rows: usize = 0;
    var first: usize = 0;
    var worst: f32 = 0;
    for (0..mine.len / width) |r| {
        const x = mine[r * width ..][0..width];
        const y = theirs[r * width ..][0..width];
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y))) {
            if (rows == 0) first = r;
            rows += 1;
        }
        for (x, y) |p, q| worst = @max(worst, @abs(p - q));
    }
    std.debug.print("info {s} layer 0: rows differing {d} of {d}, first row {d}, max abs diff {e:.3}\n", .{ name, rows, mine.len / width, first, worst });
}
