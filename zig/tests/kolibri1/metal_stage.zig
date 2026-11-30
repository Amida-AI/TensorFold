//! tf-kolibri-metal stage DUMP REV LAYER MODEL_REV: layer 0 of a real dump, stage by stage against CUDA's taps.
//! Compares the residual after attention, the router logits and the picks on the same bytes; prints the first
//! differing row with its top-8 by logit + bias and the 6th-to-7th gap. Information only: exit 0 unless setup fails.
const std = @import("std");
const core = @import("core");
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

pub fn run(init: std.process.Init, dump_path: []const u8, rev: []const u8, model: []const u8, layer: usize, with_f64: bool) !u8 {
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
    const blob = k1.probe.bytes(c);
    const cuda_attn = std.mem.bytesAsSlice(u16, try vs.load(a, io, dd, man, "stage-attn.bf16", blob));
    const attn_buf = try device.buffer(blob, mtl.ResourceOptions.shared);
    defer attn_buf.deinit();
    const res_buf = try device.buffer(c.layers * 2 * n * c.hidden * 4, mtl.ResourceOptions.shared);
    defer res_buf.deinit();
    const lg_buf = try device.buffer(n * c.experts * 4, mtl.ResourceOptions.shared);
    defer lg_buf.deinit();
    const picks_buf = try device.buffer(c.layers * n * slots * 4, mtl.ResourceOptions.shared);
    defer picks_buf.deinit();
    @memset(picks_buf.slice(u32, c.layers * n * slots), fixture.poison);
    var model_m = try fwd.Model.init(gpa, device, &w, n, n, .{});
    defer model_m.deinit();
    _ = try model_m.forward(ids, true, .{ .buf = res_buf, .picks = .{ .buf = picks_buf, .rows = n, .at = 0 }, .logits = lg_buf, .attn = attn_buf });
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
    attnReport(c, attn_buf.slice(u16, blob / 2), cuda_attn);
    report("residual", mres, cuda_res, c.hidden);
    report("router logits", mlg, cuda_lg, c.experts);
    std.debug.print("info picks layer 0: rows differing {d} of {d}\n", .{ pick_rows, n });
    const r = first_pick orelse 0;
    std.debug.print("info first differing pick row {d}: Metal {any}, CUDA {any}\n", .{ r, mpk[r * slots ..][0..slots], cpk[r * slots ..][0..slots] });
    std.debug.print("info row {d} residual hash: Metal {x:0>16}, CUDA {x:0>16}\n", .{ r, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(mres[r * c.hidden ..][0..c.hidden])), std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(cuda_res[r * c.hidden ..][0..c.hidden])) });
    printTop("Metal", mlg[r * c.experts ..][0..c.experts], bias, c.top_k);
    printTop("CUDA ", cuda_lg[r * c.experts ..][0..c.experts], bias, c.top_k);
    if (with_f64) try f64Report(a, gpa, io, real_path, c, ids, .{ mres, cuda_res }, .{ mlg, cuda_lg }, bias, .{ mpk, cpk });
    return 0;
}

/// The f64 reference (ref.zig: float64, rounded where the engine stores) over the same bytes and prompt: each backend's
/// error at layer 0's residual after attention and its routing keys (logit + bias), and every Metal-vs-CUDA route flip
/// set against the reference's own 6th-to-7th gap and the backends' key error on that row.
fn f64Report(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, path: []const u8, c: k1.config.Config, ids: []const u32, res: [2][]const f32, lg: [2][]const f32, bias: []const f32, pk: [2][]const u32) !void {
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, path);
    defer ck.close();
    var map = try k1.names.map(gpa, &ck, c);
    defer map.deinit();
    const slots = c.top_k + 1;
    const own = try a.alloc([]u32, c.layers);
    const keys = try a.alloc([]f64, c.layers);
    for (own, keys) |*o, *k| {
        o.* = try a.alloc(u32, n * slots);
        k.* = try a.alloc(f64, n * c.experts);
    }
    const want = try k1.ref.runWith(a, &map, c, ids, .{ .picks = own, .keys = keys });
    const who = [_][]const u8{ "Metal", "CUDA " };
    const key = [2][]f64{ try a.alloc(f64, n * c.experts), try a.alloc(f64, n * c.experts) };
    for (0..2) |s| {
        for (key[s], 0..) |*k, i| k.* = @as(f32, lg[s][i] + bias[i % c.experts]); // the kernels' fp32 key
        errors(who[s], "residual after attention", res[s], want.attn[0], c.hidden);
        errors(who[s], "routing keys (logit + bias)", key[s], keys[0], c.experts);
        var off: usize = 0;
        for (0..n) |r| off += @intFromBool(!std.mem.eql(u32, pk[s][r * slots ..][0..slots], own[0][r * slots ..][0..slots]));
        std.debug.print("info f64 {s} picks differ from the reference's on {d} of {d} rows\n", .{ who[s], off, n });
    }
    var flips: usize = 0;
    var inside: usize = 0;
    const sorted = try a.alloc(f64, c.experts);
    for (0..n) |r| {
        if (std.mem.eql(u32, pk[0][r * slots ..][0..slots], pk[1][r * slots ..][0..slots])) continue;
        flips += 1;
        const want_k = keys[0][r * c.experts ..][0..c.experts];
        @memcpy(sorted, want_k);
        std.mem.sort(f64, sorted, {}, std.sort.desc(f64));
        const gap = sorted[c.top_k - 1] - sorted[c.top_k];
        var noise: f64 = 0;
        for (0..2) |s| for (key[s][r * c.experts ..][0..c.experts], want_k) |x, y| {
            noise = @max(noise, @abs(x - y));
        };
        inside += @intFromBool(gap < noise);
        std.debug.print("info f64 flip row {d}: reference gap 6th to 7th {e:.3}, largest backend key error on the row {e:.3}{s}\n", .{ r, gap, noise, if (gap < noise) " (inside the error)" else "" });
    }
    std.debug.print("info f64 route flips Metal vs CUDA: {d}, of them with the reference's gap under the backends' key error: {d}\n", .{ flips, inside });
}

/// Max absolute error against the reference, and the largest per-row error relative to that row's largest |reference|.
fn errors(who: []const u8, what: []const u8, got: anytype, want: []const f64, width: usize) void {
    var worst: f64 = 0;
    var rel: f64 = 0;
    for (0..want.len / width) |r| {
        var row_err: f64 = 0;
        var row_max: f64 = 0;
        for (got[r * width ..][0..width], want[r * width ..][0..width]) |x, y| {
            row_err = @max(row_err, @abs(@as(f64, x) - y));
            row_max = @max(row_max, @abs(y));
        }
        worst = @max(worst, row_err);
        if (row_max > 0) rel = @max(rel, row_err / row_max);
    }
    std.debug.print("info f64 {s} {s}: max abs error {e:.3}, max row-relative error {e:.3}\n", .{ who, what, worst, rel });
}

fn bf(x: u16) f64 {
    return @as(f32, @bitCast(@as(u32, x) << 16));
}

/// Layer 0's attention blocks (rows 0..probe_rows-1) side by side, then row 1 recomputed in f64 from each side's own
/// q, k and v: scores, probabilities and output against that side's attention output.
fn attnReport(c: k1.config.Config, mine: []const u16, theirs: []const u16) void {
    const dh = c.head_dim;
    const p = k1.probe.rows;
    const widths = k1.probe.widths(c);
    const names = [_][]const u8{ "qkv (raw projections)", "q after norm and RoPE", "k after norm and RoPE", "v", "attention output" };
    var off: [5]usize = undefined;
    var at: usize = 0;
    for (widths, 0..) |w, b| {
        off[b] = at;
        var rows: usize = 0;
        var first: usize = p;
        var worst: f64 = 0;
        for (0..p) |r| {
            const x = mine[at + r * w ..][0..w];
            const y = theirs[at + r * w ..][0..w];
            if (!std.mem.eql(u16, x, y)) {
                rows += 1;
                first = @min(first, r);
            }
            for (x, y) |u, v| worst = @max(worst, @abs(bf(u) - bf(v)));
        }
        std.debug.print("info attn {s}: rows differing {d} of {d}, first row {d}, max abs diff {e:.3}\n", .{ names[b], rows, p, first, worst });
        at += p * w;
    }
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(dh)));
    const group = c.heads / c.kv_heads;
    for ([_][]const u16{ mine, theirs }, [_][]const u8{ "Metal", "CUDA " }) |side, who| {
        var worst: f64 = -1; // the first head always sets the record, so an exact match prints 0 with real scores
        var worst_h: usize = 0;
        var sc: [2]f64 = .{ 0, 0 };
        for (0..c.heads) |h| {
            const g = h / group;
            const q = side[off[1] + (1 * c.heads + h) * dh ..][0..dh];
            var s: [2]f64 = undefined;
            for (0..2) |j| {
                const k = side[off[2] + (j * c.kv_heads + g) * dh ..][0..dh];
                var dot: f64 = 0;
                for (q, k) |x, y| dot += bf(x) * bf(y);
                s[j] = dot * scale;
            }
            const mx = @max(s[0], s[1]);
            const e0 = @exp(s[0] - mx);
            const e1 = @exp(s[1] - mx);
            for (0..dh) |d| {
                const v0 = bf(side[off[3] + (0 * c.kv_heads + g) * dh + d]);
                const v1 = bf(side[off[3] + (1 * c.kv_heads + g) * dh + d]);
                const want = (e0 * v0 + e1 * v1) / (e0 + e1);
                const got = bf(side[off[4] + (1 * c.heads + h) * dh + d]);
                if (@abs(got - want) > worst) {
                    worst = @abs(got - want);
                    worst_h = h;
                    sc = s;
                }
            }
        }
        const e1 = @exp(sc[1] - @max(sc[0], sc[1]));
        const e0 = @exp(sc[0] - @max(sc[0], sc[1]));
        std.debug.print("info row 1 {s}: own attention output vs f64 from own q, k, v: max abs {e:.3} at head {d} (scores {d:.6} {d:.6}, probs {d:.6} {d:.6})\n", .{ who, worst, worst_h, sc[0], sc[1], e0 / (e0 + e1), e1 / (e0 + e1) });
    }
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
